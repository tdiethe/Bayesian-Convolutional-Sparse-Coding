"""Evaluate Bayesian CSC features on BEANS-Next tasks that a representation can answer directly.

* Tier 4 n-way matching (crow / giant-otter / zebra / unseen-species 4-way): fully label-free.
  The answer is the reference whose pooled posterior features are most cosine-similar to the query's.
  Scored as accuracy, exactly as the benchmark scores letters.  With ``--same-source`` the comparison is made
  in the label-free same-source space of benchmarks.beans_next.matching instead (tasks with clips of 1 s or more).
* Tier 4 few-shot detection (gibbon / dcase): a reference is "present" when its similarity to the best
  matching window of the query exceeds a threshold.  We report the label-free top-1 rule, a label-free threshold
  taken from the similarities between the references of one prompt (``reference_null``), and a threshold chosen by
  5-fold cross-validation over examples (which uses labels of the other folds).  Scored with the benchmark's
  label-wise macro-F1, per-example set F1 (empty vs empty = 1) and exact-set accuracy.
* Tier 2 presence (mammal / insect): L2 logistic-regression probe on clip features, 5-fold stratified
  cross-validation (uses labels; audio-language models are evaluated zero-shot on these).  The L2 strength
  alpha is chosen inside each outer training fold by an inner 5-fold CV (AUC) over PROBE_ALPHAS, so the test
  fold never influences it (``--probe-alpha 10`` restores the earlier fixed setting).

``--same-source`` also scores detection and presence in the learned space.  Neither gets better at its task: see
"Presence and detection in the learned space" in the README.

Every protocol is run with the CSC posterior features and with a non-learned baseline (per-band
mean/std/max of the same log-mel input), so the table isolates what the sparse code adds.

A method is ``source[@lengths][:blocks]``: source is ``bcsc``, ``logmel`` or ``both``; ``@8+16`` keeps only
the atoms of those lengths (multi-scale dictionaries); and blocks (``+``-joined,
default ``global``) choose the posterior pooling: ``global`` (per-atom energy/activation rates),
``multiscale``, ``modulation``, ``cooc`` (see bcsc.features), or ``layer2``: the pooled posterior of a
second CSC layer run on the layer-1 code (``--layer2``, see bcsc.hierarchy).  Features are standardised per task over
all its clips (label-free) and each block is weighted proportionally to 1/sqrt(dim), so no block
dominates by size.
Posterior codes are cached on disk per model, so changing the pooling does not re-run inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

from bcsc.compare import SameSource
from bcsc.features import POOL_BLOCKS, Standardizer, encode, logmel_stats, pool, temporal_pool
from bcsc.hierarchy import layer2_input, load_layer2
from bcsc.model import BayesianCSC
import benchmarks.beans_next.data as bdata
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel, load_metadata
from benchmarks.beans_next.matching import FPS, MIN_SECONDS, SOURCES, ClipEmbedder

MATCH_TASKS = ["crow-4way", "giant-otter-4way", "zebra-4way", "unseen-species-4way"]
DETECT_TASKS = ["gibbon-fewshot-detection-balanced", "dcase-fewshot-detection-balanced"]
PRESENCE_TASKS = ["mammal-presence", "insect-presence"]
LETTERS = "ABCDEFGH"
NULL_FALSE_ALARMS = 0.1  # false-alarm rate of the label-free detection threshold, chosen on the species dev set
BASELINE_BACKGROUND = None  # front end of the log-mel statistics (logmel / both); None = same as --background


def _unit(F):
    return F / (np.linalg.norm(F, axis=-1, keepdims=True) + 1e-9)


def _letters(ans: str) -> frozenset:
    a = ans.strip()
    return frozenset() if a.lower() == "none" else frozenset(x.strip() for x in a.split(","))


def set_f1(true: frozenset, pred: frozenset) -> float:
    if not true and not pred:
        return 1.0
    return 2 * len(true & pred) / (len(true) + len(pred))


def label_macro_f1(truths, preds) -> float:
    """BEANS-Next detection metric: F1 per reference label (letter) over all examples, averaged over labels.

    Labels are the letters that occur in any reference answer. ``None`` is the empty set, not a class,
    so a prediction on a ``None`` example only adds false positives. Matches the benchmark's
    ``multilabel_detection`` scoring (beans_next/runner/_utils.py).
    """
    labels = sorted(set().union(*truths))
    f1s = []
    for c in labels:
        tp = sum(c in t and c in p for t, p in zip(truths, preds))
        fp = sum(c not in t and c in p for t, p in zip(truths, preds))
        fn = sum(c in t and c not in p for t, p in zip(truths, preds))
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


class Featurizer:
    """Clip-level and windowed features for one method spec ``source[:block+block...]``."""

    def __init__(self, method: str, model: BayesianCSC | None, root: Path, codes: dict | None = None,
                 cache_dir: Path | None = None, layer2: tuple | None = None, codes2: dict | None = None):
        src, _, blocks = method.partition(":")
        src, _, lens = src.partition("@")  # bcsc@8+16: only atoms of these lengths (multi-scale ablation)
        assert src in ("bcsc", "logmel", "both"), method
        self.atoms = None
        if lens:
            self.atoms = np.flatnonzero(np.isin(model.Lk, [int(l) for l in lens.split("+")]))
            assert len(self.atoms), method
        self.src, self.model, self.root = src, model, root
        self.blocks = tuple(blocks.split("+")) if blocks else ("global",)
        assert all(b in POOL_BLOCKS + ("layer2",) for b in self.blocks), self.blocks
        self.use_layer2 = "layer2" in self.blocks and src != "logmel"
        assert not self.use_layer2 or layer2 is not None, "layer2 block needs --layer2"
        self.blocks1 = tuple(b for b in self.blocks if b != "layer2")
        self.layer2, self.codes2 = layer2, ({} if codes2 is None else codes2)
        self.codes: dict[str, dict] = {} if codes is None else codes  # shareable posterior cache
        self.cache_dir = cache_dir
        self.encode_seconds = 0.0
        self.audio_seconds = 0.0
        self._weights = None

    def _cache(self, p: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / (Path(p).stem + ".npz")

    def prepare(self, paths: list[str]) -> None:
        if self.src == "logmel":
            return
        self._prepare1(paths)
        if self.use_layer2:
            todo = [p for p in dict.fromkeys(paths) if p not in self.codes2]
            if todo:
                m2, hop = self.layer2
                self.codes2.update(zip(todo, encode(m2, [layer2_input(self.codes[p], hop) for p in todo],
                                                    verbose=False)))

    def _prepare1(self, paths: list[str]) -> None:
        todo = []
        for p in dict.fromkeys(paths):
            if p in self.codes:
                continue
            f = self._cache(p)
            if f is not None and f.exists():
                z = np.load(f)
                c = dict(Ez2=z["Ez2"].astype(np.float32), pip=z["pip"].astype(np.float32))
                if np.isfinite(c["Ez2"]).all():
                    self.codes[p] = c
                    continue
            todo.append(p)
        if not todo:
            return
        specs = [load_logmel(p, self.root) for p in todo]
        t0 = time.time()
        codes = encode(self.model, specs)
        self.encode_seconds += time.time() - t0
        self.audio_seconds += sum(s.shape[1] for s in specs) / 100.0
        for p, c in zip(todo, codes):
            self.codes[p] = c
            f = self._cache(p)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, Ez2=c["Ez2"].astype(np.float32), pip=c["pip"].astype(np.float16))

    def _parts(self, p: str, t0: int = 0, n: int | None = None) -> list[np.ndarray]:
        parts = []
        if self.src in ("bcsc", "both"):
            L = self.model.min_len  # code frames per window: n - L_min + 1 (see bcsc.features.encode)
            code = self.codes[p]
            if self.atoms is not None:
                code = dict(code, Ez2=code["Ez2"][self.atoms], pip=code["pip"][self.atoms])
            if self.blocks1:
                parts += temporal_pool(code, self.blocks1, t0, None if n is None else t0 + max(n - L + 1, 1))
            if self.use_layer2:  # layer-2 frames are `hop` layer-1 frames; its code is T2 - L2_min + 1 long
                m2, hop = self.layer2
                c2 = self.codes2[p]
                b0 = t0 // hop
                b1 = None if n is None else b0 + max(-(-n // hop) - m2.min_len + 1, 1)
                parts.append(pool(dict(c2, Ez2=c2["Ez2"][:, b0:b1], pip=c2["pip"][:, b0:b1])))
        if self.src in ("logmel", "both"):
            parts.append(logmel_stats(load_logmel(p, self.root, BASELINE_BACKGROUND), t0, None if n is None else t0 + n))
        if self._weights is None:
            # equal total weight per block, normalised so a single block has weight 1 (keeps the
            # probe's L2 penalty on the same scale whatever the number of blocks)
            D, nb = sum(len(q) for q in parts), len(parts)
            self._weights = np.concatenate([np.full(len(q), np.sqrt(D / (nb * len(q))), np.float32) for q in parts])
        return parts

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def clip(self, p: str) -> np.ndarray:
        return np.concatenate(self._parts(p))

    def windows(self, p: str, n_frames: int) -> np.ndarray:
        """Features of sliding windows of the query matching a reference of ``n_frames`` frames."""
        T = load_logmel(p, self.root).shape[1]
        n = max(n_frames, 1)
        return np.stack([np.concatenate(self._parts(p, s, n)) for s in window_starts(T, n)])


def _bits(correct) -> str:
    """Per-example outcomes as a 0/1 string, in dataset order (for paired comparisons between result files)."""
    return "".join("01"[bool(c)] for c in correct)


def _learned(embedder: ClipEmbedder | None, paths: list[str], root: Path) -> bool:
    """Whether to compare these clips in the learned space, which needs about a second of audio."""
    return embedder is not None and np.median([load_logmel(p, root).shape[1] for p in paths]) >= MIN_SECONDS * FPS


def eval_matching(df, fz: Featurizer, embedder: ClipEmbedder | None = None, source: str | None = None) -> dict:
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    if _learned(embedder, allp, fz.root):
        E = dict(zip(allp, embedder.embed(allp, source or fz.src)))
        correct = [LETTERS[int(np.argmax([E[p] @ E[ps[-1]] for p in ps[:-1]]))] == ans.strip()
                   for ps, ans in zip(df.audio_paths, df.answer)]
        return {"accuracy": float(np.mean(correct)), "n": len(correct),
                "chance": 1.0 / (len(df.audio_paths.iloc[0]) - 1), "matcher": "same-source", "correct": _bits(correct)}
    fz.prepare([p for ps in df.audio_paths for p in ps])
    st0 = Standardizer().fit(np.stack([fz.clip(p) for p in allp]))
    st = lambda F: st0(F) * fz.weights
    correct = []
    for ps, ans in zip(df.audio_paths, df.answer):
        F = _unit(st(np.stack([fz.clip(p) for p in ps])))
        pred = LETTERS[int(np.argmax(F[:-1] @ F[-1]))]
        correct.append(pred == ans.strip())
    return {"accuracy": float(np.mean(correct)), "n": len(correct), "chance": 1.0 / (len(df.audio_paths.iloc[0]) - 1),
            "correct": _bits(correct)}


def _brief(r: dict) -> dict:
    """A result without its per-example outcomes."""
    return {k: _brief(v) if isinstance(v, dict) else v for k, v in r.items()
            if k not in ("correct", "scores", "answers", "predictions", "labels", "probabilities")}


def window_starts(frames: int, n: int) -> range:
    """First frames of the windows of a query that are compared with a reference of n frames."""
    return range(0, max(frames - n, 0) + 1, max(1, n // 2))


def eval_detection(df, fz: Featurizer, seed: int = 0, embedder: ClipEmbedder | None = None, source: str | None = None) -> dict:
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    frames, learned = {p: load_logmel(p, fz.root).shape[1] for p in allp}, _learned(embedder, allp, fz.root)
    # the clip before the query is a background clip ("Here is the background environment") when
    # has_background is set; it is not a reference (earlier versions scored it as one, which only
    # affected the top-1 rule)
    prompts = [ps[:-2] if meta.get("has_background") else ps[:-1] for ps, meta in zip(df.audio_paths, df.meta)]
    if learned:
        embed = lambda paths: embedder.embed(paths, source or fz.src)
        embed(allp)  # encode everything in one go
        windows = lambda q, n: embed([(q, t, n) if n < frames[q] else q for t in window_starts(frames[q], n)])
    else:
        fz.prepare(allp)
        st0 = Standardizer().fit(np.stack([fz.clip(p) for p in allp]))
        st = lambda F: st0(F) * fz.weights
        embed = lambda paths: _unit(st(np.stack([fz.clip(p) for p in paths])))
        windows = lambda q, n: _unit(st(fz.windows(q, n)))
    scores, truths, null = [], [], {}
    for ps, ref_paths, ans in zip(df.audio_paths, prompts, df.answer):
        refs, s = embed(ref_paths), []
        for j, p in enumerate(ref_paths):
            s.append(float((windows(ps[-1], frames[p]) @ refs[j]).max()))
            null.update((frozenset((p, ref_paths[i])), float(refs[i] @ refs[j])) for i in range(j) if ref_paths[i] != p)
        scores.append(np.array(s))
        truths.append(_letters(ans))

    def predict(s, thr):
        return frozenset(LETTERS[j] for j in np.flatnonzero(s > thr))

    def metrics(preds):
        return {"macro_f1": label_macro_f1(truths, preds),
                "f1": float(np.mean([set_f1(t, p) for t, p in zip(truths, preds)])),
                "exact_set_accuracy": float(np.mean([t == p for t, p in zip(truths, preds)])),
                "predictions": ["".join(sorted(p)) for p in preds]}

    out = {"n": len(truths), "answers": ["".join(sorted(t)) for t in truths]}
    n_refs = [len(s) for s in scores]
    out["always_none"] = metrics([frozenset()] * len(truths))
    out["always_all"] = metrics([frozenset(LETTERS[:k]) for k in n_refs])
    out["top1"] = metrics([frozenset(LETTERS[int(np.argmax(s))]) for s in scores])
    # label-free threshold: the references of one prompt are different sounds, so their similarities show how high the
    # score of a wrong reference gets; allow NULL_FALSE_ALARMS of them
    thr = np.quantile(list(null.values()), 1 - NULL_FALSE_ALARMS)
    out["reference_null"] = metrics([predict(s, thr) for s in scores])
    # 5-fold CV threshold: fit on 4 folds, apply to the held-out fold. "cv_threshold" picks the threshold
    # by mean per-example set-F1 (the protocol used before), "cv_threshold_macro" by label-wise macro-F1.
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(truths)) % 5
    cand = np.unique(np.concatenate(scores))
    cand = cand[:: max(1, len(cand) // 400)]
    objectives = {
        "cv_threshold": lambda tr, th: np.mean([set_f1(truths[i], predict(scores[i], th)) for i in tr]),
        "cv_threshold_macro": lambda tr, th: label_macro_f1([truths[i] for i in tr],
                                                            [predict(scores[i], th) for i in tr]),
    }
    for name, obj in objectives.items():
        preds = [None] * len(truths)
        for f in range(5):
            tr = np.flatnonzero(folds != f)
            best = max(cand, key=lambda th: obj(tr, th))
            for i in np.flatnonzero(folds == f):
                preds[i] = predict(scores[i], best)
        out[name] = metrics(preds)
    out["scores"] = [np.round(s, 5).tolist() for s in scores]
    return out | ({"matcher": "same-source"} if learned else {})


PROBE_ALPHAS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
PROBE_ALPHA: float | None = None  # None: nested CV over PROBE_ALPHAS; a number: fixed alpha


def probe(X: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold probabilities of a logistic probe (5 stratified folds) and the L2 strength used in each fold."""
    if PROBE_ALPHA is not None:
        clf = LogisticRegression(alpha=PROBE_ALPHA, max_iter=5000)
    else:  # alpha chosen by an inner CV on each outer training fold only
        clf = GridSearchCV(LogisticRegression(max_iter=5000), {"alpha": PROBE_ALPHAS}, scoring="roc_auc",
                           cv=StratifiedKFold(5, shuffle=True, random_state=seed + 1))
    proba, alphas = np.zeros(len(y)), []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        fit = clf.fit(X[tr], y[tr])
        proba[te] = fit.predict_proba(X[te])[:, 1]
        alphas.append(float(PROBE_ALPHA if PROBE_ALPHA is not None else fit.best_params_["alpha"]))
    return proba, alphas


def rescale(X: np.ndarray) -> np.ndarray:
    """Centred features with a total variance of one per column, as after standardising: keeps the probe's L2 strengths on
    one scale without giving every column the same weight."""
    X = X - X.mean(axis=0)
    return X * np.sqrt(X.shape[1] / X.var(axis=0).sum())


def eval_presence(df, fz: Featurizer, seed: int = 0, embedder: ClipEmbedder | None = None, source: str | None = None) -> dict:
    paths = [ps[0] for ps in df.audio_paths]
    learned = _learned(embedder, paths, fz.root)
    if learned:
        X = rescale(embedder.embed(paths, source or fz.src))
    else:
        fz.prepare(paths)
        X = np.stack([fz.clip(p) for p in paths])
        X = Standardizer().fit(X)(X) * fz.weights  # label-free, as for the other protocols
    y = (df.answer.str.lower().str.startswith("yes")).to_numpy().astype(int)
    proba, alphas = probe(X, y, seed)
    return {"accuracy": float(np.mean((proba > 0.5) == y)), "auc": float(roc_auc_score(y, proba)), "n": len(y),
            "alpha": alphas, "labels": _bits(y), "probabilities": np.round(proba, 6).tolist(),
            **({"matcher": "same-source"} if learned else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("models/bcsc_k64_l32_median_v2.npz"))
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--tasks", nargs="*", default=MATCH_TASKS + DETECT_TASKS + PRESENCE_TASKS)
    ap.add_argument("--methods", nargs="*", default=["bcsc", "logmel", "both"],
                    help="source[:blocks]; source in bcsc/logmel/both, blocks +-joined from "
                         + ",".join(POOL_BLOCKS))
    ap.add_argument("--no-code-cache", action="store_true", help="do not cache posterior codes on disk")
    ap.add_argument("--layer2", type=Path, default=None, help="second-layer model for the layer2 pooling block")
    ap.add_argument("--out", type=Path, default=Path("results/beans_next.json"))
    ap.add_argument("--background", default=bdata.BACKGROUND, choices=["median", "median_rect", "pcen", "none"],
                    help="front-end background removal applied to the cached raw log-mels")
    ap.add_argument("--probe-alpha", type=float, default=None,
                    help="fixed L2 strength of the presence probe (default: nested CV over PROBE_ALPHAS)")
    ap.add_argument("--baseline-background", default=None, choices=["median", "median_rect", "pcen", "none"],
                    help="front end of the log-mel statistics baseline (default: same as --background)")
    ap.add_argument("--same-source", type=Path, default=None,
                    help="comparison model from benchmarks.beans_next.matching: match clips, detect references and "
                         "probe for presence in its label-free same-source space (tasks with clips of 1 s or more). "
                         "Adds the methods logmel+corr and both+corr (with band correlations; tasks with shorter "
                         "clips use logmel and both)")
    args = ap.parse_args()
    if args.same_source and not set(args.methods) <= set(SOURCES):
        ap.error(f"--same-source supports the methods {', '.join(SOURCES)}")
    bdata.BACKGROUND = args.background
    global PROBE_ALPHA, BASELINE_BACKGROUND
    PROBE_ALPHA = args.probe_alpha
    BASELINE_BACKGROUND = args.baseline_background

    df = load_metadata(args.root)
    model = BayesianCSC.load(args.model) if any(not m.startswith("logmel") for m in args.methods) else None
    cache_dir = None if args.no_code_cache or model is None else args.root / "codes" / f"{args.model.stem}_{args.background}"
    results: dict = {"background": args.background, "baseline_background": args.baseline_background or args.background,
                     "probe_alpha": args.probe_alpha or "nested", "tasks": {}}
    if model is not None:
        results.update(model=str(args.model), K=model.K, L=model.L, prior=model.prior,
                       atom_lens=sorted(set(model.Lk.tolist())))
    shared_codes: dict = {}
    layer2, codes2 = (load_layer2(args.layer2) if args.layer2 else None), {}
    if layer2 is not None:
        results.update(layer2=str(args.layer2), K2=layer2[0].K, L2=layer2[0].L, layer2_hop=layer2[1])
    embedder = None
    if args.same_source:
        embedder = ClipEmbedder(SameSource.load(args.same_source), model, args.root)
        results["same_source"] = str(args.same_source)
    for method in args.methods:
        fz = Featurizer(method.removesuffix("+corr") if embedder else method, model, args.root, shared_codes, cache_dir,
                        layer2, codes2)
        for t in args.tasks:
            sub = df[df.task == t]
            print(f"[{method}] {t} ({len(sub)} examples)", flush=True)
            score = eval_matching if t in MATCH_TASKS else eval_detection if t in DETECT_TASKS else eval_presence
            r = score(sub, fz, embedder=embedder, source=method)
            results["tasks"].setdefault(t, {})[method] = r
            print("   ", json.dumps(_brief(r)), flush=True)
        if fz.audio_seconds > 0:
            results["encode_speed"] = {
                "audio_hours": fz.audio_seconds / 3600, "encode_seconds": fz.encode_seconds,
                "realtime_factor": fz.audio_seconds / max(fz.encode_seconds, 1e-9)}
            print("    encoding:", json.dumps(results["encode_speed"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
