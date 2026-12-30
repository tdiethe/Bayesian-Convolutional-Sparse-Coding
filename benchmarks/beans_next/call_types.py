"""Can the three gibbon call types be told apart? (Tier 4 gibbon, references A/B/C = multiple-pulse /
single-pulse call / duet.)

    python -m benchmarks.beans_next.call_types --out results/detection_calltypes/summary.json

Only 91 of 200 queries contain a call: 79 A, 8 B, 4 C. So the question is measured on those 91 true-call queries:
given that a call is present, which reference does it match? Type assignments (all label-free, fixed before
running):

* ``contrast_argmax``: argmax over letters of the contrast score s_j (contrast_detection.py; log-mel and BCSC
  reconstruction channels).
* ``gibbon_cosine``: cosine between the query's and each reference's background-z profile, restricted to the
  channels the example's references jointly stand out in (pooled weights > 0).
* ``envelope``: the gibbon-band envelope (frame energy weighted by the pooled reference weights, z-scored against
  background frames). Descriptors: log peak, fraction of frames above the background 95th percentile, number of
  onsets, longest run above it. These are standardised over all clips, and the nearest reference is taken
  (Euclidean distance).
* ``elbo_gain_argmax``: argmax of the reference-conditioned ELBO gain (ref_conditioned.py, saved scores).

Reported: confusion counts, per-type recall with Wilson 95% intervals, macro-recall (chance 1/3), and the
label-wise macro-F1 of the full answer "detector fires -> the assigned single letter" (detector: log-mel contrast,
pooled score, CFAR 0.9). This is compared with "detector fires -> all letters" (0.326).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

import benchmarks.beans_next.contrast_detection as cd
from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_metadata
from benchmarks.beans_next.evaluate import LETTERS, _letters, label_macro_f1

TASK = "gibbon-fewshot-detection-balanced"
N_REF = 3
SEEDS = {"L=32": ["k64_l32_median_v2", "k64_l32_median_s1", "k64_l32_median_s2"],
         "multi-scale": ["k64_ms8-64_median", "k64_ms8-64_median_s1", "k64_ms8-64_median_s2"]}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 3), round(c + h, 3))


def assignments(sub, X: dict, win: int = 50) -> dict:
    """letter index per example for the label-free assignments that need channels X."""
    ex = [cd.roles(ps, N_REF) for ps in sub.audio_paths]
    allp = list(X)
    f = {p: uniform_filter1d(X[p], win, axis=1, mode="nearest").max(axis=1) for p in allp}
    bgs = sorted({b for _, b, _ in ex} - {None})
    Fb = np.stack([f[b] for b in bgs])
    mu, sd = Fb.mean(0), Fb.std(0) + 1e-6
    z = {p: (f[p] - mu) / sd for p in allp}
    # frame-level background statistics for the envelope
    fr = np.concatenate([X[b] for b in bgs], axis=1)
    fmu, fsd = fr.mean(1), fr.std(1) + 1e-6

    def envelope(p, w):
        e = (w[:, None] * (X[p] - fmu[:, None]) / fsd[:, None]).sum(0) / (w.sum() + 1e-9)
        return uniform_filter1d(e, 10, mode="nearest")

    out = {"contrast_argmax": [], "gibbon_cosine": [], "envelope": []}
    env_cache, desc = {}, {}
    for refs, _, q in ex:
        W = [np.maximum(z[r], 0) for r in refs]
        out["contrast_argmax"].append(int(np.argmax([(z[q] @ w) / (w.sum() + 1e-9) for w in W])))
        wp = np.maximum(np.mean([z[r] for r in refs], axis=0), 0)
        sel = wp > 0
        u = lambda v: v[sel] / (np.linalg.norm(v[sel]) + 1e-9)
        out["gibbon_cosine"].append(int(np.argmax([u(z[r]) @ u(z[q]) for r in refs])))
        key = tuple(refs)
        if key not in env_cache:
            thr = np.quantile(np.concatenate([envelope(b, wp) for b in bgs]), 0.95)
            env_cache[key] = (wp, thr)
        wp_, thr = env_cache[key]
        for p in refs + [q]:
            if (key, p) not in desc:
                e = envelope(p, wp_)
                above = e > thr
                runs = np.diff(np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]) != 0))[::2]
                desc[key, p] = np.array([e.max(), above.mean(), int(np.sum(np.diff(above.astype(int)) == 1)),
                                         runs.max() if len(runs) else 0.0])
    D = np.stack(list(desc.values()))
    dmu, dsd = D.mean(0), D.std(0) + 1e-9
    for refs, _, q in ex:
        key = tuple(refs)
        dq = (desc[key, q] - dmu) / dsd
        out["envelope"].append(int(np.argmin([np.linalg.norm((desc[key, r] - dmu) / dsd - dq) for r in refs])))
    return {k: np.array(v) for k, v in out.items()}


def report(truths, assign, fires) -> dict:
    calls = [i for i, t in enumerate(truths) if t]
    true_idx = {i: LETTERS.index(next(iter(truths[i]))) for i in calls}
    conf = np.zeros((N_REF, N_REF), int)
    for i in calls:
        conf[true_idx[i], assign[i]] += 1
    rec = {LETTERS[c]: {"recall": round(conf[c, c] / max(conf[c].sum(), 1), 3), "n": int(conf[c].sum()),
                        "wilson95": wilson(int(conf[c, c]), int(conf[c].sum()))} for c in range(N_REF)}
    single = [frozenset(LETTERS[assign[i]]) if fires[i] else frozenset() for i in range(len(truths))]
    return {"confusion_true_by_assigned": conf.tolist(), "per_type": rec,
            "macro_recall": round(float(np.mean([v["recall"] for v in rec.values()])), 3),
            "macro_f1_detector_single_letter": round(label_macro_f1(truths, single), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    df = load_metadata(args.root)
    sub = df[df.task == TASK]
    truths = [_letters(a) for a in sub.answer]
    paths = list(dict.fromkeys(p for ps in sub.audio_paths for p in ps))
    # detector: log-mel contrast, pooled score, CFAR 0.9 (as in the Gibbon detection section)
    Xlm = cd.channels("logmel", paths, None, args.root, None)
    sc = cd.contrast_scores(sub, N_REF, Xlm, 50)
    fires = sc["P"] > np.quantile(sc["P_null"], 0.9, axis=1)
    allr = frozenset(LETTERS[:N_REF])
    res = {"n_calls": int(sum(bool(t) for t in truths)),
           "detector_fires": int(fires.sum()),
           "macro_f1_detector_all_letters": round(label_macro_f1(truths, [allr if f else frozenset() for f in fires]), 3),
           "macro_f1_detector_always_A": round(label_macro_f1(truths, [frozenset("A") if f else frozenset()
                                                                       for f in fires]), 3),
           "methods": {}}
    print({k: v for k, v in res.items() if k != "methods"})

    def add(name, assign):
        r = report(truths, assign, fires)
        res["methods"].setdefault(name, []).append(r)
        print(f"  {name}: conf {r['confusion_true_by_assigned']} macro-recall {r['macro_recall']} "
              f"single-letter macro-F1 {r['macro_f1_detector_single_letter']}", flush=True)

    for name, a in assignments(sub, Xlm).items():
        add(f"logmel_{name}", a)
    for g, stems in SEEDS.items():
        for s in stems:
            model = BayesianCSC.load(Path(f"models/bcsc_{s}.npz"))
            Xr = cd.channels("recon", paths, model, args.root, None)
            for name, a in assignments(sub, Xr).items():
                add(f"recon_{g}_{name}", a)
            S = np.load(f"results/detection_refcond/{s}_elbo_gain_scores.npz")["S"]
            add(f"refcond_{g}_elbo_gain_argmax", np.argmax(S, axis=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
