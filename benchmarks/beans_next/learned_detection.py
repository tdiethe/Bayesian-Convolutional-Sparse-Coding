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
calibrated on pairs of crops from the same and from different unlabelled recordings.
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
from benchmarks.beans_next.matching import FLOORS, FPS, columns, crop_features, fit_same_source, loudest_crops, select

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
def curves(S: np.ndarray, species: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, TPR, FPR): per query, the share of matching and of confusing recordings that score above each
    threshold.  Confusers are the other species of the query's ``pool``."""
    same = species[:, None] == species[None, :]
    neg = (pool[:, None] == pool[None, :]) & ~same
    np.fill_diagonal(same, False)
    assert same.any(axis=1).all(), "every recording needs a partner"
    v = np.concatenate([np.sort(S[same]), np.sort(S[neg])[:: max(1, int(neg.sum()) // 100000)]])
    grid = np.unique(np.quantile(v[: same.sum()], np.linspace(0, 1, GRID // 2)).tolist()
                     + np.quantile(v[same.sum() :], 1 - np.geomspace(1e-4, 1, GRID // 2)).tolist())
    above = lambda s: 1 - np.searchsorted(np.sort(s), grid, side="right") / len(s)
    return grid, np.stack([above(S[q][same[q]]) for q in range(len(S))]), np.stack([above(S[q][neg[q]]) for q in range(len(S))])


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


# ---------------------------------------------------------------------------------------------- command line
def dev_scores(d: dict, model, comparers: dict[str, SameSource], corpus: list[np.ndarray], win: int):
    """Yield (name, similarity matrix of the dev clips, label-free "same source" threshold or None)."""
    one = lambda specs, pick_win, **kw: crop_features(specs, model, 1, pick_win, pick=loudest_crops, **kw)[:-1]
    clips = [loudest_crops(load_logmel(p), 1, win, step=1)[0] for p in d["clip"]]
    F = one(clips, win, floors=(PLAIN,))[0]
    for src in ("logmel",) if model is None else ("logmel", "both"):
        X = F[:, columns(src, F.shape[1])]
        X = Standardizer().fit(X)(X)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        yield f"{src}, cosine", X @ X.T, None
    pairs = [loudest_crops(S, 2, win) for S in corpus if S.shape[1] >= 2 * win][:COHORT]
    g, flat = np.repeat(np.arange(len(pairs)), [len(p) for p in pairs]), [c for p in pairs for c in p]
    first = np.unique(g, return_index=True)[1]
    for fitted, comparer in comparers.items():
        w = min(win, 300) if fitted == "3 s" else win
        X, C = one(clips, w)[0], one(flat, w)[0]
        for src in ("logmel+corr",) if model is None else ("logmel+corr", "both", "both+corr"):
            m, c = select(comparer, src, X), columns(src, X.shape[1])
            for kind in ("same-source cosine", "log Bayes factor"):
                S, A = pair_scores(m, X[:, c], X[:, c], kind), pair_scores(m, X[:, c], C[first][:, c], kind)
                T = same_source_threshold(pair_scores(m, C[:, c], C[:, c], kind), g, 1 / (1 + TASKS[win / FPS]))
                yield f"{src}, {kind} ({fitted})", S, T
                yield f"{src}, {kind} ({fitted}), s-norm", s_norm(S, A), None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel features only)")
    ap.add_argument("--same-source", type=Path, required=True, help="comparison model from benchmarks.beans_next.matching")
    ap.add_argument("--own-length", action="store_true", help="also fit a comparison model on crops of each task's length")
    ap.add_argument("--corpus", type=Path, default=Path("results/same_source_clips.txt"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d, model = devset.load(), BayesianCSC.load(args.model) if args.model else None
    corpus = [load_logmel(p) for p in args.corpus.read_text().split()]
    _, inv = np.unique(d["species"], return_inverse=True)
    n = inv.max() + 1  # bootstrap over species: the first row is the estimate, the others are replicates
    W = np.concatenate([np.ones((1, len(inv))), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 1000)[:, inv]])
    W /= W.sum(axis=1, keepdims=True)
    fmt = lambda a: "{:.3f} [{:.3f}, {:.3f}]".format(a[0], *np.quantile(a[1:], [0.025, 0.975]))
    res: dict = dict(model=str(args.model), same_source=str(args.same_source), table={})
    for seconds, k in TASKS.items():
        win, base = int(round(seconds * FPS)), None
        comparers = {"3 s": SameSource.load(args.same_source)}
        if args.own_length:
            comparers[f"{seconds} s"] = fit_same_source(corpus, model, win=win)
        for name, S, same in dev_scores(d, model, comparers, corpus, win):
            thr, tpr, fpr = curves(S, d["species"], d["class"])
            tpr, fpr = W @ tpr, W @ fpr
            f1, rows = episode_f1(tpr, fpr, k), np.arange(len(W))
            at = {"auc": auc(tpr, fpr), "best F1": f1.max(axis=1),
                  "F1, wrong references as null": f1[rows, np.abs(fpr - NULL_FALSE_ALARMS).argmin(axis=1)]}
            if same is not None:
                at["F1, same source more likely"] = f1[:, min(np.searchsorted(thr, same), len(thr) - 1)]
            base = base or at
            res["table"][f"{seconds} s / {name}"] = {m: dict(value=fmt(a), vs_first=fmt(a - base[m]) if m in base else None)
                                                     for m, a in at.items()}
            print(f"{seconds} s  {name:50s}" + "  ".join(f"{m} {fmt(a)}" for m, a in at.items()), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
