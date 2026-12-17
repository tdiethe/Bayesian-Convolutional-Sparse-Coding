"""Per-letter F1 and a paired bootstrap over examples for the log-mel contrast detector on gibbon.

    python -m benchmarks.beans_next.contrast_bootstrap

Compares the label-free ``shared_cfar0.9`` answers with "always all references" on the same resampled
examples (2000 resamples), so the interval is for the *difference* in label-wise macro-F1.
"""

from __future__ import annotations

import numpy as np

import benchmarks.beans_next.contrast_detection as cd
from benchmarks.beans_next.data import DEFAULT_ROOT, load_metadata
from benchmarks.beans_next.evaluate import LETTERS, _letters, label_macro_f1

TASK = "gibbon-fewshot-detection-balanced"


def per_letter(truths, preds):
    out = {}
    for c in sorted(set().union(*truths)):
        tp = sum(c in t and c in p for t, p in zip(truths, preds))
        fp = sum(c not in t and c in p for t, p in zip(truths, preds))
        fn = sum(c in t and c not in p for t, p in zip(truths, preds))
        out[c] = round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0
    return out


def main() -> None:
    df = load_metadata(DEFAULT_ROOT)
    s = df[df.task == TASK]
    n_ref = cd.N_REFS[TASK]
    paths = list(dict.fromkeys(p for ps in s.audio_paths for p in ps))
    sc = cd.contrast_scores(s, n_ref, cd.channels("logmel", paths, None, DEFAULT_ROOT, None), 50)
    truths = [_letters(a) for a in s.answer]
    allr = frozenset(LETTERS[:n_ref])
    thr = np.quantile(sc["P_null"], 0.9, axis=1)
    shared = [allr if p > t else frozenset() for p, t in zip(sc["P"], thr)]
    always = [allr] * len(truths)
    print("answer counts:", {k: sum(1 for t in truths if t == k) for k in set(truths)})
    print("shared_cfar0.9: macro-F1 %.3f, per letter %s, fires on %d/%d queries" % (
        label_macro_f1(truths, shared), per_letter(truths, shared), sum(bool(p) for p in shared), len(truths)))
    print("always all:     macro-F1 %.3f, per letter %s" % (label_macro_f1(truths, always), per_letter(truths, always)))
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        idx = rng.integers(0, len(truths), len(truths))
        T = [truths[i] for i in idx]
        d.append(label_macro_f1(T, [shared[i] for i in idx]) - label_macro_f1(T, [always[i] for i in idx]))
    d = np.array(d)
    print("paired bootstrap of the difference: mean %.3f, 95%% interval [%.3f, %.3f], P(diff <= 0) = %.4f" % (
        d.mean(), *np.percentile(d, [2.5, 97.5]), (d <= 0).mean()))


if __name__ == "__main__":
    main()
