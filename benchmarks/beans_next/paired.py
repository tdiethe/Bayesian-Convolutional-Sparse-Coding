"""Compare recipes on one benchmark task: mean over dictionary seeds, 95% bootstrap intervals over examples, paired.

    python -m benchmarks.beans_next.paired dcase-fewshot-detection-balanced \
        "results/learned_tasks/cosine_k64_*.json::both::cv_threshold_macro" \
        "results/learned_tasks/same_source_k64_*.json::both+corr::reference_null"

A recipe is ``FILES::METHOD`` or, for detection, ``FILES::METHOD::THRESHOLD RULE``, where FILES is a glob over result files of
``evaluate.py``, one per dictionary, and the rule is one of theirs or a number, which is applied to the stored scores as
a fixed threshold.  The first recipe is the reference of the differences.  Every replicate resamples the
examples of the task and averages the score over the dictionaries, so an interval covers the choice of examples, not
that of the dictionary (the standard deviation over the dictionaries is printed next to it).  Predictions are kept as
they are: thresholds and probes are not fitted again on a resample.
"""

from __future__ import annotations

import argparse
import glob
import json
from string import ascii_uppercase

import numpy as np


# ---------------------------------------------------------------------------------------------- weighted scores
def weighted_auc(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUC of scores p under each row of the example weights w (ties count half)."""
    _, rank = np.unique(p, return_inverse=True)
    pos, neg = np.zeros((2, len(w), rank.max() + 1))
    for b in range(len(w)):
        pos[b], neg[b] = (np.bincount(rank, w[b] * (y == c), minlength=rank.max() + 1) for c in (1, 0))
    below = np.cumsum(neg, axis=1) - 0.5 * neg
    return (pos * below).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def auc_within(p: np.ndarray, y: np.ndarray, w: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """``weighted_auc`` over the pairs of a positive and a negative example that share a stratum."""
    won, pairs = np.zeros((2, len(w)))
    for g in np.unique(strata):
        m = strata == g
        n = (w[:, m] @ (y[m] == 1)) * (w[:, m] @ (y[m] == 0))
        ok = n > 0
        won[ok] += weighted_auc(p[m], y[m], w[ok][:, m]) * n[ok]
        pairs += n
    return won / pairs


def weighted_macro_f1(truths: list, preds: list, w: np.ndarray) -> np.ndarray:
    """``evaluate.label_macro_f1`` under each row of the example weights w; answers are collections of letters."""
    labels = sorted(set().union(*truths))
    T, P = (np.array([[c in a for c in labels] for a in answers]) for answers in (truths, preds))
    tp, fp, fn = w @ (T & P), w @ (~T & P), w @ (T & ~P)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    return np.nanmean(np.where(w @ T > 0, f1, np.nan), axis=1)  # a label without positives in a resample is left out


def scores(run: dict, w: np.ndarray, rule: str | None = None) -> dict[str, np.ndarray]:
    """Scores of one run of one task (an entry of ``evaluate.py``'s results) under each row of the example weights."""
    mean = lambda x: w @ np.asarray(x, float) / w.sum(axis=1)
    if "correct" in run:  # matching
        return {"accuracy": mean([int(c) for c in run["correct"]])}
    if "probabilities" in run:  # presence
        p, y = np.array(run["probabilities"]), np.array([int(c) for c in run["labels"]])
        return {"accuracy": mean((p > 0.5) == y), "auc": weighted_auc(p, y, w)}
    return {"macro_f1": weighted_macro_f1(run["answers"], predictions(run, rule), w)}


def predictions(run: dict, rule: str) -> list[str]:
    """Answers of a detection run under one of its threshold rules, or under a fixed threshold given as a number."""
    if rule in run:
        return run[rule]["predictions"]
    return ["".join(c for c, x in zip(ascii_uppercase, s) if x > float(rule)) for s in run["scores"]]


def load_runs(task: str, recipe: str) -> tuple[list[dict], list[str]]:
    """The results of a recipe on one task, one per file, and its threshold rule as a list (empty if it has none)."""
    files, method, *rule = recipe.split("::")
    runs = [json.loads(open(f).read())["tasks"][task][method] for f in sorted(glob.glob(files))]
    if not runs:
        raise FileNotFoundError(files)
    return runs, rule


# ---------------------------------------------------------------------------------------------- bootstrap
def bootstrap_weights(groups: np.ndarray, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """(1 + n_boot, n) example weights: a row of ones, then replicates that resample groups of examples.

    The same groups always give the same weights, so differences between recipes are paired.
    """
    _, g = np.unique(groups, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), n_boot)
    return np.concatenate([np.ones((1, len(g))), counts[:, g]])


def interval(a: np.ndarray, b: np.ndarray | None = None) -> list[float]:
    """Estimate and 95% interval of a, or of the paired difference a - b: a value, then bootstrap replicates."""
    d = a if b is None else a - b
    return [float(d[0]), *(float(q) for q in np.nanquantile(d[1:], [0.025, 0.975]))]


def compare(task: str, recipes: list[str], n_boot: int = 2000) -> dict[str, dict]:
    """Table of recipes (``FILES::METHOD[::RULE]``): value, standard deviation over runs and difference to the first."""
    out, base, size = {}, None, None
    for recipe in recipes:
        runs, rule = load_runs(task, recipe)
        size = size or runs[0]["n"]
        if any(r["n"] != size for r in runs):
            raise ValueError("the runs do not cover the same examples")
        w = bootstrap_weights(np.arange(size), n_boot)
        each = [scores(r, w, *rule) for r in runs]
        s = {k: np.mean([e[k] for e in each], axis=0) for k in each[0]}
        base = base or s
        out[recipe] = {k: dict(value=interval(v), sd=float(np.std([e[k][0] for e in each], ddof=1)) if len(each) > 1 else 0.0,
                               vs_first=interval(v, base[k]), runs=len(each)) for k, v in s.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("recipes", nargs="+", metavar="FILES::METHOD[::RULE]")
    args = ap.parse_args()
    print(f"{args.task}: mean over runs ± standard deviation [95% interval over examples], difference to the first recipe")
    for recipe, metrics in compare(args.task, args.recipes).items():
        print(recipe)
        for k, m in metrics.items():
            print("    {:9s} {:.3f} ± {:.3f} [{:.3f}, {:.3f}]   {:+.3f} [{:+.3f}, {:+.3f}]   (runs: {})".format(
                k, m["value"][0], m["sd"], *m["value"][1:], *m["vs_first"], m["runs"]))


if __name__ == "__main__":
    main()
