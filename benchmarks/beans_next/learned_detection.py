"""Dev experiment for few-shot detection in the learned space: one threshold decides whether a reference is present.

    python -m benchmarks.beans_next.learned_detection --model models/bcsc_k64_l32_median_v2.npz \
        --same-source models/same_source_k64_l32_median_v2.npz --out results/detection_learned/dev_k64_l32_median_v2.json

In 4-way matching only the ranking of the references of one query matters.  In detection one threshold serves all
queries, so scores must also be comparable *across* queries.  All clips of a task have the same length (dcase 1.96 s,
gibbon 3.96 s), so a query has a single window and a score compares two clips.

Data: the species dev set (``devset.py``), every recording cut to its loudest stretch of the task's length.  Two
recordings of one species are a match; recordings of different species of the same class are not.  Scores:

* ``cosine``  plain cosine of standardised features over the clip: what evaluate.py does;
* ``same-source cosine``, ``log Bayes factor``  in the same-source space of ``bcsc.compare``, fitted on 3 s crops or
  (``--own-length``) on crops of the task's length;
* ``s-norm``  symmetric score normalisation: each score is standardised by the two clips' scores against a cohort of
  unlabelled recordings, which corrects for clips that look similar to everything.

Metrics: the pooled AUC, and the F1 of episodes shaped like the tasks, with K references of which one matches in half
of the episodes.  Its expectation is a closed form in the true- and false-positive rates, so nothing is sampled.  It is
reported at the best threshold and at two label-free ones: ``NULL_FALSE_ALARMS`` of the wrong references pass (on a real
task, the references of one prompt show how high wrong references score), and "same source is more likely than not",
calibrated on pairs of crops from the same and from different unlabelled recordings.  ``best_f1_other_session`` counts
only matches from another recording session (``devset.other_session``), which a score cannot find by the recording
conditions alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from bcsc.compare import SameSource
from bcsc.features import Standardizer
from bcsc.model import BayesianCSC
from benchmarks.beans_next import devset
from benchmarks.beans_next.data import load_logmel
from benchmarks.beans_next.evaluate import NULL_FALSE_ALARMS
from benchmarks.beans_next.matching import FIT_CROPS, FLOORS, FPS, WIN, columns, crop_features, loudest_crops, select
from benchmarks.beans_next.paired import bootstrap_weights, interval

GRID = 2000  # thresholds at which the rates are tabulated
TASKS = {1.96: 4, 3.96: 3}  # clip length in seconds -> references per prompt (dcase, gibbon)
COHORT = 1000  # unlabelled recordings for score normalisation and calibration
PLAIN = (1e-3, 1e-3)  # the pooling floors of evaluate.py's cosine; the learned space uses FLOORS


# ---------------------------------------------------------------------------------------------- scores
def s_norm(S: np.ndarray, A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """Symmetric score normalisation of S (n, m).

    A (n, cohort) and B (m, cohort; default A) hold the scores of the rows' and the columns' clips against a cohort.
    """
    B = A if B is None else B
    za = (S - A.mean(axis=1)[:, None]) / (A.std(axis=1)[:, None] + 1e-9)
    zb = (S - B.mean(axis=1)[None, :]) / (B.std(axis=1)[None, :] + 1e-9)
    return (za + zb) / 2


def pair_scores(comparer, X: np.ndarray, Y: np.ndarray, kind: str) -> np.ndarray:
    """(n, m) scores between clips that are one crop each, in the space of a fitted ``SameSource`` model."""
    if kind == "log Bayes factor":
        return comparer.log_bayes_factor(X, Y)
    n, m = np.arange(len(X)), np.arange(len(Y))
    return comparer.clip_embeddings(X, n) @ comparer.clip_embeddings(Y, m).T


# ---------------------------------------------------------------------------------------------- dev metrics
def curves(S: np.ndarray, species: np.ndarray, pool: np.ndarray, partners: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """(queries, thresholds, TPR, FPR): per query, the share of matching and of confusing recordings that score above each
    threshold.  Matches are recordings of the query's species, if given only its ``partners`` (n, n); queries without a
    match are left out.  Confusers are the other species of the query's ``pool``."""
    same = species[:, None] == species[None, :]
    neg = (pool[:, None] == pool[None, :]) & ~same
    np.fill_diagonal(same, False)
    if partners is not None:
        same &= partners
    queries = np.flatnonzero(same.any(axis=1))
    v = np.concatenate([np.sort(S[same]), np.sort(S[neg])[:: max(1, int(neg.sum()) // 100000)]])
    grid = np.unique(np.quantile(v[: same.sum()], np.linspace(0, 1, GRID // 2)).tolist()
                     + np.quantile(v[same.sum() :], 1 - np.geomspace(1e-4, 1, GRID // 2)).tolist())
    above = lambda s: 1 - np.searchsorted(np.sort(s), grid, side="right") / len(s)
    return queries, grid, np.stack([above(S[q][same[q]]) for q in queries]), np.stack([above(S[q][neg[q]]) for q in queries])


def episode_f1(tpr: np.ndarray, fpr: np.ndarray, k: int, hit: float = 0.5) -> np.ndarray:
    """Expected F1 of answers "every reference above the threshold" in episodes with k references, one of which matches
    with probability ``hit`` and none otherwise."""
    tp = hit * tpr
    return 2 * tp / np.maximum(tp + (k - hit) * fpr + hit, 1e-12)  # 2 TP / (2 TP + FP + FN)


def auc(tpr: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    """Area under (fpr, tpr) curves tabulated at increasing thresholds (last axis)."""
    one, zero = np.ones(tpr.shape[:-1] + (1,)), np.zeros(tpr.shape[:-1] + (1,))
    t, f = np.concatenate([one, tpr, zero], axis=-1), np.concatenate([one, fpr, zero], axis=-1)
    return ((t[..., 1:] + t[..., :-1]) / 2 * -np.diff(f, axis=-1)).sum(axis=-1)


def same_source_threshold(S: np.ndarray, groups: np.ndarray, prior: float) -> float:
    """Score at which "same recording" becomes more likely than not, given scores S between unlabelled crops."""
    same = groups[:, None] == groups[None, :]
    off = ~np.eye(len(S), dtype=bool)
    x = np.concatenate([S[same & off], S[~same][:: max(1, int((~same).sum()) // 20000)]])
    y = np.arange(len(x)) < (same & off).sum()
    fit = LogisticRegression(class_weight="balanced").fit(((x - x.mean()) / x.std())[:, None], y)
    z = (np.log((1 - prior) / prior) - fit.intercept_[0]) / fit.coef_[0, 0]
    return float(z * x.std() + x.mean())


# ---------------------------------------------------------------------------------------------- dev experiment
def dev_features(model, clips: list[np.ndarray], corpus: list[np.ndarray], win: int, own: bool = False) -> dict[str, np.ndarray]:
    """Features for ``dev_scores``: ``clip`` and ``plain`` (the dev clips, cut to win frames), ``cohort`` with ``group`` (two
    loud crops of each of ``COHORT`` unlabelled recordings) and, with ``own``, ``fit`` and ``fit_group`` (crops to fit a
    comparison model at this length).  ``clip_3s`` and ``cohort_3s`` are their loudest 3 s if they are longer."""
    one = lambda specs, **kw: crop_features(specs, model, 1, pick=loudest_crops, **kw)[:-1]
    cuts = [loudest_crops(S, 1, win, step=1)[0] for S in clips]
    out = dict(zip(("plain", "clip"), one(cuts, win=win, floors=(PLAIN, FLOORS))))
    order = [i for i in np.random.default_rng(0).permutation(len(corpus)) if corpus[i].shape[1] >= 2 * win]
    some = [loudest_crops(corpus[i], 2, win) for i in order[:COHORT]]
    flat = [c for crops in some for c in crops]
    out["cohort"], out["group"] = one(flat, win=win)[0], np.repeat(np.arange(len(some)), [len(c) for c in some])
    if win > WIN:
        out["clip_3s"], out["cohort_3s"] = one(cuts)[0], one(flat)[0]
    if own:
        out["fit"], out["fit_group"] = crop_features([S for S in corpus if S.shape[1] >= 2 * win], model, FIT_CROPS, win)
    return out


def dev_scores(f: dict[str, np.ndarray], comparer: SameSource, prior: float):
    """Yield (name, scores between the dev clips, label-free threshold or None) for every kind of score."""
    d = f["clip"].shape[1]
    code = d > len(columns("logmel+corr", d))
    for source in ("logmel", "both") if code else ("logmel",):
        X = f["plain"][:, columns(source, d)]
        X = Standardizer().fit(X)(X)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        yield f"{source} / cosine", X @ X.T, None
    first = np.unique(f["group"], return_index=True)[1]
    fitted = {"3 s": (comparer, "_3s" if "clip_3s" in f else "")}
    if "fit" in f:
        fitted["own length"] = SameSource(comparer.shrink).fit(f["fit"], f["fit_group"]), ""
    for source in ("logmel+corr", "both", "both+corr") if code else ("logmel+corr",):
        c = columns(source, d)
        for length, (model, part) in fitted.items():
            m, X, C = select(model, source, f["clip"]), f["clip" + part][:, c], f["cohort" + part][:, c]
            for kind in ("same-source cosine", "log Bayes factor"):
                S, A = pair_scores(m, X, X, kind), pair_scores(m, X, C[first], kind)
                yield (f"{source} / {kind}, fitted on {length}", S,
                       same_source_threshold(pair_scores(m, C, C, kind), f["group"], prior))
                yield f"{source} / {kind}, fitted on {length}, s-norm", s_norm(S, A), None


def dev_metrics(S: np.ndarray, species: np.ndarray, pool: np.ndarray, k: int, threshold: float | None,
                other_session: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics of a score: the estimate, then bootstrap replicates that resample species (the same ones in every call)."""
    W = bootstrap_weights(species, 1000)

    def rates(partners=None):
        queries, thr, tpr, fpr = curves(S, species, pool, partners)
        w = W[:, queries] / W[:, queries].sum(axis=1, keepdims=True)
        return thr, w @ tpr, w @ fpr

    thr, tpr, fpr = rates()
    f1 = episode_f1(tpr, fpr, k)
    out = {"auc": auc(tpr, fpr), "best_f1": f1.max(axis=1),
           "null_f1": f1[np.arange(len(W)), np.abs(fpr - NULL_FALSE_ALARMS).argmin(axis=1)],
           "best_f1_other_session": episode_f1(*rates(other_session)[1:], k).max(axis=1)}
    return out if threshold is None else out | {"posterior_f1": f1[:, min(np.searchsorted(thr, threshold), len(thr) - 1)]}


def tabulate(cells: dict[str, dict[str, dict[str, np.ndarray]]]) -> dict[str, dict]:
    """{"length / source / score": {metric: value and paired differences}}; "mean" averages the clip lengths.

    ``vs_current`` is the difference to plain cosine (with the code if there is one), ``vs_simplest`` to the same-source
    cosine fitted on 3 s crops with the same features, ``vs_logmel`` to the same score without the code.
    """
    cells = dict(cells)
    cells["mean"] = {name: {k: np.mean([c[name][k] for c in cells.values()], axis=0) for k in m}
                     for name, m in next(iter(cells.values())).items()}
    out = {}
    for cell, table in cells.items():
        current = "both / cosine" if "both / cosine" in table else "logmel / cosine"
        for name, m in table.items():
            source, kind = name.split(" / ")
            others = dict(current=current, simplest=f"{source} / same-source cosine, fitted on 3 s",
                          logmel=f"{source.replace('both', 'logmel', 1)} / {kind}")
            out[f"{cell} / {name}"] = {
                k: dict(value=interval(v), **{f"vs_{o}": interval(v, table[n][k]) for o, n in others.items()
                                              if n != name and k in table.get(n, {})}) for k, v in m.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel features only)")
    ap.add_argument("--same-source", type=Path, required=True, help="comparison model from benchmarks.beans_next.matching")
    ap.add_argument("--own-length", action="store_true", help="also fit a comparison model on crops of each task's length")
    ap.add_argument("--corpus", type=Path, default=Path("results/same_source_clips.txt"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d, model = devset.load(), BayesianCSC.load(args.model) if args.model else None
    clips, corpus = [load_logmel(p) for p in d["clip"]], [load_logmel(p) for p in args.corpus.read_text().split()]
    comparer, other, cells, thresholds = SameSource.load(args.same_source), devset.other_session(d["recording"]), {}, {}
    for seconds, k in TASKS.items():
        f = dev_features(model, clips, corpus, int(round(seconds * FPS)), args.own_length)
        cell = cells[f"{seconds} s"] = {}
        for name, S, thr in dev_scores(f, comparer, 1 / (k + 1)):
            cell[name] = dev_metrics(S, d["species"], d["class"], k, thr, other)
            if thr is not None:
                thresholds[f"{seconds} s / {name}"] = thr
    table = tabulate(cells)
    for name, m in table.items():
        print(f"{name:75s}" + "  ".join("{} {:.3f} [{:.3f}, {:.3f}]".format(k, *v["value"]) for k, v in m.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(model=str(args.model), same_source=str(args.same_source),
                                            same_source_thresholds=thresholds, table=table), indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
