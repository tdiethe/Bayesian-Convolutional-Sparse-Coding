"""Train the dictionary itself to tell same-source from different-source crops (a negative result, see README).

    python -m benchmarks.beans_next.train_same_source train --out models/same_source_trained.npz
    python -m benchmarks.beans_next.train_same_source score models/bcsc_k64_l32_median_v2.npz models/same_source_trained.npz
    python -m benchmarks.beans_next.train_same_source average --batches 200 --out gradient.npz
    python -m benchmarks.beans_next.train_same_source step --gradient gradient.npz
    python -m benchmarks.beans_next.train_same_source network --out results/same_source_training/network.json

The loss is the negative log posterior probability of the right partner: each of 64 recordings gives two 3 s crops,
and the softmax of the log Bayes factors of the same-source model (``bcsc.compare``, running covariances) says
which crops belong together.  Its gradient reaches the atoms through the E-step by implicit differentiation
(``bcsc.implicit``).  Every atom takes normalised momentum steps on the unit sphere, and the priors follow by the usual
closed-form updates.

``score`` refits the matcher to each dictionary on the same clean crops and reports 1-of-320 matching of held-out recordings
and expected 4-way species accuracy on the dev set.  ``average`` measures how much of the gradient independent
batches share, and ``step`` moves the dictionary along, against and randomly around the averaged gradient.
``network`` trains a small convolutional network on the same pairs with the same kind of loss (needs PyTorch): a
reference for how far this training signal goes with a flexible model.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from bcsc.compare import SameSource
from bcsc.features import encode, pool
from bcsc.frontend import remove_background
from bcsc.implicit import dictionary_gradient, match_loss, pooled_features
from bcsc.model import BayesianCSC
from benchmarks.beans_next import devset
from benchmarks.beans_next.data import DEFAULT_ROOT, _cache_file, load_logmel
from benchmarks.beans_next.matching import CLIP_CROPS, FLOORS, WIN, cut, loudest_crops

N_HELD, N_FIT, BATCH, MAX_FRAMES = 320, 600, 64, 12000
TAUS = np.geomspace(0.7, 12, 18)


def unit(D: np.ndarray) -> np.ndarray:
    return D / np.sqrt((D.astype(np.float64) ** 2).sum(axis=(1, 2), keepdims=True))


def split(path: Path) -> tuple[list[str], list[str]]:
    """(training, held-out) recordings of the clip list, in a fixed random order."""
    clips = path.read_text().split()
    i = np.random.default_rng(0).permutation(len(clips))
    return [clips[j] for j in i[N_HELD:]], [clips[j] for j in i[:N_HELD]]


class Pairs:
    """Random pairs of non-overlapping 3 s crops; with probability ``mix`` a crop gets another recording's background."""

    def __init__(self, clips: list[str], mix: float = 0.5, seed: int = 0):
        self.raw = [np.load(_cache_file(DEFAULT_ROOT, p), mmap_mode="r")[:, :MAX_FRAMES].astype(np.float16) for p in clips]
        self.median = [np.median(S.astype(np.float32), axis=1, keepdims=True) for S in self.raw]
        self.mix, self.rng, self.order = mix, np.random.default_rng(seed), []

    def _finish(self, x: np.ndarray, i: int) -> np.ndarray:
        if self.rng.random() >= self.mix:
            return np.maximum(x - self.median[i], -3)
        j = int(self.rng.integers(len(self.raw)))  # the quietest of four stretches of another recording
        starts = self.rng.integers(0, self.raw[j].shape[1] - WIN + 1, 4)
        noise = min((self.raw[j][:, s : s + WIN].astype(np.float32) for s in starts),
                    key=lambda z: (z - self.median[j]).max(axis=0).mean())
        noise = noise + np.median(self.median[i]) - np.median(self.median[j]) + self.rng.uniform(-2, 3)
        frames = self.rng.integers(0, self.raw[i].shape[1], WIN)  # estimates the median of the mixture
        median = np.median(np.logaddexp(self.raw[i][:, frames].astype(np.float32), noise), axis=1, keepdims=True)
        return np.maximum(np.logaddexp(x, noise) - median, -3).astype(np.float32)

    def batch(self, n: int = BATCH) -> list[np.ndarray]:
        """n first crops followed by their n partners."""
        if len(self.order) < n:
            self.order = list(self.rng.permutation(len(self.raw)))
        idx, self.order = self.order[:n], self.order[n:]
        A, B = [], []
        for i in idx:
            S = self.raw[i]
            a, b = np.sort(self.rng.integers(0, S.shape[1] - 2 * WIN + 1, 2))
            A.append(self._finish(S[:, a : a + WIN].astype(np.float32), i))
            B.append(self._finish(S[:, b + WIN : b + 2 * WIN].astype(np.float32), i))
        return A + B


class RunningModel:
    """Same-source model from exponentially averaged covariances of crop pairs."""

    def __init__(self, decay: float = 0.95):
        self.decay, self.n = decay, 0

    def update(self, F: np.ndarray) -> SameSource:
        n = len(F) // 2
        d, mean = F[:n] - F[n:], F.mean(axis=0)
        W, T = d.T @ d / (2 * n), (F - mean).T @ (F - mean) / len(F)
        w = max(1.0 / (self.n + 1), 1 - self.decay)
        if self.n == 0:
            self.mean, self.W, self.T = mean, W, T
        else:
            e = mean - self.mean
            self.T += w * (T + (1 - w) * np.outer(e, e) - self.T)
            self.W += w * (W - self.W)
            self.mean = self.mean + w * e
        self.n += 1
        m = SameSource()
        m.mean, m.sd = self.mean, np.sqrt(np.diag(self.T)) + 1e-6
        s = np.outer(m.sd, m.sd)
        m.W, m.B = self.W / s, (self.T - self.W) / s
        return m._diagonalise()


def best_tau(F: np.ndarray, comparer: SameSource) -> float:
    n = len(F) // 2
    return float(TAUS[np.argmin([match_loss(F[:n], F[n:], comparer, t)[0] for t in TAUS])])


# ---------------------------------------------------------------------------------------------- scoring
class Scorer:
    """Refit the matcher to a dictionary, then score held-out pairs and (optionally) the dev set."""

    def __init__(self, clips: Path):
        train, held = split(clips)
        self.dev = devset.load()
        self.fit = [cut(load_logmel(p), 4) for p in train[:N_FIT]]
        H = [load_logmel(p) for p in held]
        at = lambda S, q: S[:, int(np.clip(q * S.shape[1] - WIN // 2, 0, S.shape[1] - WIN)) :][:, :WIN]
        self.held = [at(S, 0.25) for S in H] + [at(S, 0.75) for S in H]
        self.dev_crops = [loudest_crops(load_logmel(p), CLIP_CROPS) for p in self.dev["clip"]]

    def __call__(self, model: BayesianCSC, with_dev: bool = True) -> dict:
        F = lambda crops: np.stack([pool(c, floors=FLOORS) for c in encode(model, crops, verbose=False)])
        group = lambda clips: np.repeat(np.arange(len(clips)), [len(c) for c in clips])
        flat = lambda clips: [c for x in clips for c in x]
        m, H, n = SameSource().fit(F(flat(self.fit)), group(self.fit)), F(self.held), len(self.held) // 2
        loss, acc = min((match_loss(H[:n], H[n:], m, t)[:2] for t in TAUS), key=lambda x: x[0])
        out = dict(pair_loss=loss, pair_accuracy=acc)
        if with_dev:
            E = m.clip_embeddings(F(flat(self.dev_crops)), group(self.dev_crops))
            out["per_query"] = devset.expected_nway(E @ E.T, self.dev["species"], self.dev["class"])
        return out

    def report(self, name: str, r: dict, base: dict | None) -> dict:
        line = f"{name:32s} pairs: loss {r['pair_loss']:.3f} accuracy {r['pair_accuracy']:.3f}"
        res = {k: r[k] for k in ("pair_loss", "pair_accuracy")}
        if "per_query" in r:
            res["dev"] = devset.bootstrap(r["per_query"], self.dev["species"])
            line += "   dev {:.3f} [{:.3f}, {:.3f}]".format(*res["dev"])
            if base is not None:
                res["dev_vs_first"] = devset.bootstrap(r["per_query"], self.dev["species"], base["per_query"])
                line += "   vs first {:+.3f} [{:+.3f}, {:+.3f}]".format(*res["dev_vs_first"])
        print(line, flush=True)
        return res


# ---------------------------------------------------------------------------------------------- commands
def load_model(path: Path) -> BayesianCSC:
    m = BayesianCSC.load(path)
    m.D = unit(m.D).astype(np.float32)
    return m


def batch_gradient(model, X, comparer, tau, n_rounds=4, **kw):
    """(posterior, features, loss, accuracy, gradient) of one batch of pairs."""
    post = model.infer(X, n_rounds=n_rounds)
    F, back = pooled_features(post, FLOORS)
    n = len(F) // 2
    if comparer is None:
        return post, F, None, None, None
    loss, acc, d1, d2 = match_loss(F[:n], F[n:], comparer, tau)
    return post, F, loss, acc, dictionary_gradient(model, X, post, *back(np.concatenate([d1, d2])), **kw)


def train(args) -> None:
    model, t0 = load_model(args.model), time.time()
    if args.random_init:  # positive control: atoms of white noise leave plenty to learn
        model.D = unit(np.random.default_rng(1).standard_normal(model.D.shape)).astype(np.float32)
        model.save(args.out.with_name(args.out.stem + "_init.npz"))
    D0, pairs, running = model.D.copy(), Pairs(split(args.clips)[0], args.mix, args.seed), RunningModel()
    for _ in range(12):
        comparer = running.update(batch_gradient(model, pairs.batch(), None, None)[1])
    tau = best_tau(batch_gradient(model, pairs.batch(), None, None)[1], comparer)
    M, V, hyper, log = np.zeros(model.D.shape), np.zeros(model.K), None, []
    for step in range(1, args.steps + 1):
        post, F, loss, acc, g = batch_gradient(model, pairs.batch(), comparer, tau, couple=args.couple)
        M, V = 0.9 * M + 0.1 * g, 0.99 * V + 0.01 * (g**2).sum(axis=(1, 2))
        lr = args.lr * min(1.0, step / 20) * 0.5 * (1 + np.cos(np.pi * max(0, step - 20) / max(args.steps - 20, 1)))
        move = M / (1 - 0.9**step) / np.sqrt(V / (1 - 0.99**step))[:, None, None]
        model.D = unit(model.D - lr * move).astype(np.float32)
        stats = [np.asarray(s, np.float64) for s in (
            post.pip.sum(axis=(0, 2)), (post.mu**2 + post.s).sum(axis=(0, 2)), post.valid.sum(axis=(0, 2)))]
        hyper = stats if hyper is None else [0.95 * a + 0.05 * b for a, b in zip(hyper, stats)]
        model._update_slab_hyper(*(20 * h for h in hyper))
        model.qa, model.qb = np.asarray(model.qa, np.float32), np.asarray(model.qb, np.float32)
        comparer, tau = running.update(F), 0.95 * tau + 0.05 * best_tau(F, comparer)
        log.append((loss, acc))
        if step % 50 == 0 or step == args.steps:
            angle = np.arccos(np.clip((model.D * D0).sum(axis=(1, 2)), -1, 1)).mean()
            print(f"step {step}: batch loss {np.mean(log[-50:], axis=0)[0]:.3f} accuracy "
                  f"{np.mean(log[-50:], axis=0)[1]:.3f}  mean atom angle {angle:.3f}  {time.time() - t0:.0f} s", flush=True)
            model.save(args.out)


def score(args) -> None:
    scorer, base, res = Scorer(args.clips), None, {}
    for p in args.models:
        r = scorer(load_model(p))
        res[p.stem] = scorer.report(p.stem, r, base)
        base = base or r
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))


def average(args) -> None:
    model, train_clips = load_model(args.model), split(args.clips)[0]
    pairs, warm = Pairs(train_clips, 0.0, 5), RunningModel(decay=0.98)
    for _ in range(40):
        comparer = warm.update(batch_gradient(model, pairs.batch(), None, None)[1])
    halves, norms = np.zeros((2,) + model.D.shape), []
    cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
    for b in range(args.batches):
        g = batch_gradient(model, pairs.batch(), comparer, 1.5, couple=args.couple)[-1]
        halves[b % 2] += g
        norms.append((g**2).sum())
        if (b + 1) % 20 == 0:
            total = halves.sum(axis=0)  # |sum|^2 = sum |g|^2 + sum of all cross terms
            pairwise = ((total**2).sum() - np.sum(norms)) / (b * np.sum(norms))
            print(f"{b + 1} batches: mean cosine between single batches {pairwise:+.4f}, between halves "
                  f"{cos(*halves):+.3f}", flush=True)
    np.savez_compressed(args.out, gradient=halves.sum(axis=0).astype(np.float32), batches=args.batches,
                        half_cosine=cos(*halves), batch_cosine=pairwise)


def step(args) -> None:
    model, scorer = load_model(args.model), Scorer(args.clips)
    tangent = lambda d: unit(d - (d * model.D).sum(axis=(1, 2), keepdims=True) * model.D)
    g, rng = tangent(np.load(args.gradient)["gradient"]), np.random.default_rng(0)
    base, res = None, {}
    for name, d, angle in [("start", g, 0.0)] + [
            (f"{n}, {a} rad", s, a) for a in args.angles
            for n, s in (("along -gradient", -g), ("along +gradient", g),
                         ("random 1", tangent(rng.standard_normal(g.shape))), ("random 2", tangent(rng.standard_normal(g.shape))))]:
        m = copy.copy(model)
        m.D = (np.cos(angle) * model.D + np.sin(angle) * d).astype(np.float32)
        r = scorer(m, with_dev=True)
        res[name] = scorer.report(name, r, base)
        base = base or r
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))


def network(args) -> None:
    import torch
    from torch import nn
    from torch.nn import functional as fn

    torch.manual_seed(args.seed)
    layer = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, 2, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    conv = nn.Sequential(layer(1, 32, 5), layer(32, 64, 3), layer(64, 128, 3), layer(128, 192, 3))
    head, log_scale = nn.Linear(192 * 4 * 2, 128), nn.Parameter(torch.tensor(2.5))

    def embed(crops):
        z = conv(torch.from_numpy(np.stack(crops).astype(np.float32))[:, None] / 3)
        return fn.normalize(head(torch.cat([z.mean(dim=3), z.amax(dim=3)], dim=1).flatten(1)), dim=1)

    pairs, params = Pairs(split(args.clips)[0], args.mix, args.seed), [*conv.parameters(), *head.parameters(), log_scale]
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.steps)
    log, t0, target = [], time.time(), torch.arange(96)
    for step in range(1, args.steps + 1):
        E = embed(pairs.batch(96))
        S = E[:96] @ E[96:].T * log_scale.exp()
        loss = (fn.cross_entropy(S, target) + fn.cross_entropy(S.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        log.append((loss.item(), (S.argmax(1) == target).float().mean().item()))
        if step % 100 == 0:
            print(f"step {step}: loss {np.mean(log[-100:], axis=0)[0]:.3f} accuracy "
                  f"{np.mean(log[-100:], axis=0)[1]:.3f}  {time.time() - t0:.0f} s", flush=True)
    conv.eval()
    scorer = Scorer(args.clips)

    @torch.no_grad()
    def F(crops):
        tile = lambda c: np.tile(c, (1, WIN // c.shape[1] + 1))[:, :WIN]  # repeat clips shorter than 3 s
        return np.concatenate([embed([tile(c) for c in crops[i : i + 128]]).numpy() for i in range(0, len(crops), 128)])

    H, n = F(scorer.held), len(scorer.held) // 2
    S, d = H[:n] @ H[n:].T, np.arange(n)
    clip = np.repeat(np.arange(len(scorer.dev_crops)), [len(c) for c in scorer.dev_crops])
    crops = [c for x in scorer.dev_crops for c in x]
    E = np.zeros((len(scorer.dev_crops), 128))
    np.add.at(E, clip, F(crops))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    from benchmarks.beans_next.matching import columns, crop_features, select

    X, sp = crop_features(crops, None, 1)[0], scorer.dev["species"]
    X, closed = X[:, columns("logmel+corr", X.shape[1])], select(SameSource.load(args.same_source), "logmel+corr", X)
    sims = {"network": E @ E.T}
    for k, m in (("same-source", closed), ("whitened", closed.whitening())):  # the closed-form spaces of bcsc.compare
        C = m.clip_embeddings(X, clip)
        sims |= {k: C @ C.T, f"network + {k}": E @ E.T + C @ C.T}
    res = dict(pair_accuracy=float(((S.argmax(1) == d).mean() + (S.argmax(0) == d).mean()) / 2))
    print(f"held-out pairs: accuracy {res['pair_accuracy']:.3f}")
    for pool_ in ("class", "genus"):
        a = {k: devset.expected_nway(Z, sp, scorer.dev[pool_]) for k, Z in sims.items()}
        for k, v in a.items():
            res[f"{k} / {pool_}"] = devset.bootstrap(v, sp)
            line = f"same-{pool_} confusers  {k:22s} {res[f'{k} / {pool_}'][0]:.3f}"
            ref = k.split(" + ")[-1] if " + " in k else "same-source"
            if ref != k:
                res[f"{k} / {pool_} vs {ref}"] = diff = devset.bootstrap(v, sp, a[ref])
                line += f"   vs {ref} " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*diff)
            print(line, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    cmds = {f.__name__: sub.add_parser(f.__name__) for f in (train, score, average, step, network)}
    for name, p in cmds.items():
        p.add_argument("--clips", type=Path, default=Path("results/same_source_clips.txt"))
        p.add_argument("--out", type=Path, required=name in ("train", "average", "network"))
        if name == "score":
            p.add_argument("models", type=Path, nargs="+", help="dictionaries; differences are to the first")
        elif name != "network":
            p.add_argument("--model", type=Path, default=Path("models/bcsc_k64_l32_median_v2.npz"))
        if name in ("train", "average"):
            p.add_argument("--couple", action="store_true", help="solve for how the coefficients react to each other")
    cmds["train"].add_argument("--steps", type=int, default=500)
    cmds["train"].add_argument("--lr", type=float, default=0.015, help="largest step per atom, in radians")
    cmds["train"].add_argument("--mix", type=float, default=0.5, help="share of crops with another recording's background")
    cmds["train"].add_argument("--random-init", action="store_true", help="start from white-noise atoms")
    cmds["train"].add_argument("--seed", type=int, default=0)
    cmds["network"].add_argument("--steps", type=int, default=1500)
    cmds["network"].add_argument("--mix", type=float, default=0.5)
    cmds["network"].add_argument("--seed", type=int, default=0)
    cmds["network"].add_argument("--same-source", type=Path, default=Path("models/same_source_logmel.npz"),
                                 help="closed-form matcher to compare with")
    cmds["average"].add_argument("--batches", type=int, default=200)
    cmds["step"].add_argument("--gradient", type=Path, required=True)
    cmds["step"].add_argument("--angles", type=float, nargs="*", default=[0.2])
    args = ap.parse_args()
    globals()[args.command](args)


if __name__ == "__main__":
    main()
