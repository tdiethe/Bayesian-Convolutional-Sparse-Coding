"""Few-shot detection in the learned space: is a reference sound present in the query, decided by one global threshold.

    python -m benchmarks.beans_next.learned_detection --dev --model models/bcsc_k64_l32_median_v2.npz \
        --same-source models/same_source_k64_l32_median_v2.npz --out results/detection_learned/dev_k64_l32_median_v2.json

In 4-way matching only the ranking of the references of one query matters.  In detection one threshold serves all
queries, so scores must also be comparable *across* queries.  All clips of a task have the same length (dcase 1.96 s,
gibbon 3.96 s), so a query has a single window and a score compares two clips.

Dev set: the species dev set (``devset.py``) with every recording cut to its loudest stretch of the task's length.  A
pair of recordings of one species is a match; pairs of different species of the same class are not.  Scores
(``pair_scores``):

* ``cosine``  plain cosine of standardised code and log-mel statistics: what evaluate.py does;
* ``same-source cosine``, ``log Bayes factor``  in the same-source space of ``bcsc.compare``, fitted on 3 s crops or on
  crops of the task's own length;
* ``+ s-norm``  symmetric score normalisation: every score is standardised by the two clips' scores against a cohort of
  unlabelled recordings, which removes clips that look similar to everything.

Metrics (``curves``, ``episode_f1``): the pooled AUC, and the F1 of episodes shaped like the tasks: K references, one
of which matches in half of the episodes.  Over the dev set its expectation is a closed form in the true- and
false-positive rates, so nothing is sampled.
"""

from __future__ import annotations

import numpy as np

GRID = 2000  # thresholds at which the rates are tabulated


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
