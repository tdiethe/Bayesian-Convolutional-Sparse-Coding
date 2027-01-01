"""Dev experiment for the presence tasks: which clip features should the probe see?

    python -m benchmarks.beans_next.presence --fetch
    python -m benchmarks.beans_next.presence --model models/bcsc_k64_l32_median_v2.npz \
        --same-source models/same_source_k64_l32_median_v2.npz --out results/presence_learned/dev_k64_l32_median_v2.json

The probe is that of ``evaluate.py`` (L2 logistic regression, its strength chosen by nested cross-validation).  Only its
input changes (``RECIPES``):

* ``clip``        the whole clip: log-mel statistics, with ``both`` also the pooled BCSC posterior (what evaluate.py does);
* ``clip+corr``   the same and band correlations;
* ``crops``       all these features averaged over the loudest 3 s crops of the clip, as in the matcher;
* ``crops-max``   their maximum over those crops: presence asks whether the animal calls *anywhere* in the clip;
* ``whitened``, ``same-source``  the clip embeddings of ``bcsc.compare``, fitted on unlabelled recordings.

The recipes are compared on two tasks that ``evaluate.py`` does not score, bird- and amphibian-presence, without the
examples that share a recording with an evaluated task or with the corpora the dictionary and the matcher were
trained on.  Extra features pay off or overfit depending on the number of labels, so the probe sees balanced random
subsets of 448 and 636 examples, the sizes of mammal- and insect-presence.  Intervals resample species.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bcsc.compare import SameSource
from bcsc.features import Standardizer, band_correlations, encode, logmel_stats, pool
from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import _row_sources, fetch_and_featurize, load_logmel, load_metadata, source_ids
from benchmarks.beans_next.evaluate import DETECT_TASKS, MATCH_TASKS, PRESENCE_TASKS, probe, rescale
from benchmarks.beans_next.matching import CLIP_CROPS, N_CORR, columns, crop_features, loudest_crops, select
from benchmarks.beans_next.paired import auc_within, bootstrap_weights, interval, weighted_auc

TASKS = ("bird-presence", "amphibian-presence")
CORPORA = [Path("results/pretrain_clips_8h.txt"), Path("results/same_source_clips.txt")]  # dictionary, matcher
SIZES = (448, 636)  # examples in mammal-presence and insect-presence
RECIPES = ("clip", "clip+corr", "crops", "crops-max", "whitened", "same-source")
SOURCES = ("both", "logmel")  # with and without the code


# ---------------------------------------------------------------------------------------------- examples
def examples() -> dict[str, dict[str, np.ndarray]]:
    """Clips, labels (1 = present), species and archive of each dev task, without recordings that are used elsewhere."""
    df = load_metadata()
    used = source_ids(df[df.task.isin(MATCH_TASKS + DETECT_TASKS + PRESENCE_TASKS)])
    for f in CORPORA:
        want = set(f.read_text().split())
        used |= source_ids(df[df.audio_paths.map(lambda ps: any(p in want for p in ps))])
    out = {}
    for t in TASKS:
        d = df[df.task == t]
        d = d[~d.apply(lambda r: bool(_row_sources(r) & used), axis=1)]
        out[t] = dict(clip=np.array([ps[0] for ps in d.audio_paths]),
                      y=d.answer.str.lower().str.startswith("yes").to_numpy().astype(int),
                      species=np.array([str(m.get("species")) for m in d.meta]),
                      archive=np.array([str(s[0]) for s in d.source_datasets]))
    return out


def subsets(y: np.ndarray, n: int, partitions: int = 4, seed: int = 0) -> list[np.ndarray]:
    """Balanced random subsets of n examples, disjoint within each of ``partitions`` random partitions."""
    rng, out, h = np.random.default_rng(seed), [], n // 2
    for _ in range(partitions):
        pos, neg = (rng.permutation(np.flatnonzero(y == c)) for c in (1, 0))
        out += [np.sort(np.concatenate([pos[i * h : (i + 1) * h], neg[i * h : (i + 1) * h]]))
                for i in range(min(len(pos), len(neg)) // h)]
    return out


# ---------------------------------------------------------------------------------------------- features
def raw_features(clips: list[str], model: BayesianCSC | None, whole: bool = True, crops: bool = True,
                 batch: int = 250) -> dict[str, np.ndarray]:
    """``whole``: (clips, features) of whole clips; ``crops`` and ``clip``: features and clip index of the loudest crops.

    Columns as in ``matching.crop_features``.  Whole clips keep the default pooling floors, as in evaluate.py.
    """
    size = np.array([load_logmel(p).shape[1] for p in clips])
    W, F, C = {}, {}, {}
    for idx in np.array_split(np.argsort(size, kind="stable"), max(1, len(clips) // batch)):  # similar lengths, bounded memory
        specs = [load_logmel(clips[i]) for i in idx]
        if whole:
            codes = encode(model, specs, verbose=False) if model is not None else [None] * len(specs)
            for i, S, c in zip(idx, specs, codes):
                W[i] = np.concatenate([pool(c) if c is not None else [], logmel_stats(S), band_correlations(S)])
        if crops:
            f, g = crop_features(specs, model, CLIP_CROPS, pick=loudest_crops)
            for j, i in enumerate(idx):
                F[i], C[i] = f[g == j], np.full(int((g == j).sum()), i)
    out, order = {}, range(len(clips))
    if whole:
        out["whole"] = np.stack([W[i] for i in order]).astype(np.float32)
    if crops:
        out["crops"], out["clip"] = (np.concatenate([A[i] for i in order]) for A in (F, C))
    return out


def over_crops(F: np.ndarray, clip: np.ndarray, n: int, how: str) -> np.ndarray:
    """Mean or maximum of the crop features of each of n clips."""
    if how == "max":
        out = np.full((n, F.shape[1]), -np.inf)
        np.maximum.at(out, clip, F)
        return out
    out = np.zeros((n, F.shape[1]))
    np.add.at(out, clip, F)
    return out / np.bincount(clip, minlength=n)[:, None]


def take(raw: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """The features of some clips (``rows`` may repeat), with their crops renumbered."""
    out = {}
    if "whole" in raw:
        out["whole"] = raw["whole"][rows]
    if "crops" in raw:
        count = np.bincount(raw["clip"])
        start = np.cumsum(count) - count  # crops are stored clip by clip
        out["crops"] = raw["crops"][np.concatenate([np.arange(start[r], start[r] + count[r]) for r in rows])]
        out["clip"] = np.repeat(np.arange(len(rows)), count[rows])
    return out


def probe_input(recipe: str, source: str, raw: dict[str, np.ndarray], space=None) -> np.ndarray:
    """(clips, D) probe features, scaled to a total variance of D so that one grid of L2 strengths serves every recipe.

    Standardised recipes give every block (code, log-mel statistics, band correlations) the same total variance.
    ``space`` embeds the crops for the recipes ``whitened`` and ``same-source`` (see ``learned_space``).
    """
    n = len(raw["whole"]) if recipe.startswith("clip") else int(raw["clip"].max()) + 1
    if space is not None:
        F = raw["crops"][:, columns(f"{source}+corr", raw["crops"].shape[1])]
        return rescale(space.clip_embeddings(F, raw["clip"], n))
    F = raw["whole"] if recipe.startswith("clip") else over_crops(
        raw["crops"], raw["clip"], n, "max" if recipe == "crops-max" else "mean")
    blocks = [F[:, columns(s, F.shape[1])] for s in (("bcsc",) if source == "both" else ()) + ("logmel",)]
    if recipe != "clip":
        blocks.append(F[:, -N_CORR:])
    D = sum(b.shape[1] for b in blocks)
    return np.concatenate([Standardizer().fit(b)(b) * np.sqrt(D / (len(blocks) * b.shape[1])) for b in blocks], axis=1)


def learned_space(recipe: str, source: str, comparer: SameSource | None, raw: dict[str, np.ndarray]):
    """The space of a recipe in which crops are embedded (None for the standardised recipes)."""
    if recipe not in ("whitened", "same-source"):
        return None
    m = select(comparer, f"{source}+corr", raw["crops"])
    return m.whitening() if recipe == "whitened" else m


# ---------------------------------------------------------------------------------------------- scoring
def probabilities(data: dict, clips: list[str], raw: dict, comparer: SameSource | None, recipes, sources,
                  partitions: int = 4) -> dict[str, list]:
    """Out-of-fold probabilities of every recipe: {"task size / source / recipe": [[examples, probabilities], ...]}."""
    at, out = {p: i for i, p in enumerate(clips)}, {}
    for t, d in data.items():
        rows = np.array([at[p] for p in d["clip"]])
        for n in SIZES:
            parts = subsets(d["y"], n, partitions)
            for source in sources:
                for recipe in recipes:
                    space = learned_space(recipe, source, comparer, raw)
                    p = [probe(probe_input(recipe, source, take(raw, rows[i]), space), d["y"][i])[0] for i in parts]
                    out[key := f"{t} {n} / {source} / {recipe}"] = [[i.tolist(), np.round(q, 6).tolist()] for i, q in zip(parts, p)]
                    print(f"{key:55s} accuracy {np.mean([((q > 0.5) == d['y'][i]).mean() for i, q in zip(parts, p)]):.3f}", flush=True)
    return out


def tabulate(data: dict, probs: dict[str, list]) -> dict[str, dict]:
    """Accuracy, AUC and AUC over pairs of clips from one archive (labels depend on the archive, so it is a shortcut),
    averaged over subsets, with 95% intervals; "mean" averages the tasks and sizes.

    ``vs_first`` is the paired difference to the first recipe, ``vs_logmel`` to the same recipe without the code.
    """
    size = np.cumsum([len(d["y"]) for d in data.values()])[:-1]
    W = dict(zip(data, np.split(bootstrap_weights(np.concatenate([d["species"] for d in data.values()]), 1000), size, axis=1)))
    cells: dict = {}
    for key, runs in probs.items():
        (cell, name), t = key.split(" / ", 1), key.split()[0]
        y, archive, each = data[t]["y"], data[t]["archive"], []
        for i, p in runs:
            p, w = np.array(p), W[t][:, i]
            each.append(dict(accuracy=w @ ((p > 0.5) == y[i]) / w.sum(axis=1), auc=weighted_auc(p, y[i], w),
                             auc_within_archive=auc_within(p, y[i], w, archive[i])))
        cells.setdefault(cell, {})[name] = {k: np.mean([e[k] for e in each], axis=0) for k in each[0]}
    names = [n for n in next(iter(cells.values())) if all(n in c for c in cells.values())]
    cells["mean"] = {n: {k: np.mean([c[n][k] for c in cells.values()], axis=0) for k in cells[cell][n]} for n in names}
    out = {}
    for cell, table in cells.items():
        first = next(iter(table))
        for name, s in table.items():
            row = out[f"{cell} / {name}"] = {k: dict(value=interval(v), vs_first=interval(v, table[first][k])) for k, v in s.items()}
            twin = name.replace("both", "logmel", 1)
            if twin != name and twin in table:
                for k, v in s.items():
                    row[k]["vs_logmel"] = interval(v, table[twin][k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download and featurise the clips, then stop")
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel features only)")
    ap.add_argument("--same-source", type=Path, default=None, help="comparison model from benchmarks.beans_next.matching")
    ap.add_argument("--recipes", nargs="*", default=list(RECIPES), choices=RECIPES)
    ap.add_argument("--sources", nargs="*", default=None, choices=SOURCES)
    ap.add_argument("--partitions", type=int, default=4, help="random partitions of a task into subsets")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    data = examples()
    clips = sorted({p for d in data.values() for p in d["clip"]})
    if args.fetch:
        fetch_and_featurize(clips)
        return
    model, t0 = (BayesianCSC.load(args.model) if args.model else None), time.time()
    comparer = SameSource.load(args.same_source) if args.same_source else None
    raw = raw_features(clips, model, any(r.startswith("clip") for r in args.recipes),
                       any(not r.startswith("clip") for r in args.recipes))
    print(f"features of {len(clips)} clips in {time.time() - t0:.0f} s", flush=True)
    probs = probabilities(data, clips, raw, comparer, args.recipes, args.sources or (SOURCES if model else ("logmel",)),
                          args.partitions)
    table = tabulate(data, probs)
    for key, s in table.items():
        print(f"{key:55s}" + "".join("  {} {:.3f} [{:.3f}, {:.3f}]  {:+.3f} [{:+.3f}, {:+.3f}]".format(
            k, *v["value"], *v["vs_first"]) for k, v in s.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(model=str(args.model), same_source=str(args.same_source), table=table), indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
