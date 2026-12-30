"""Few-shot detection by dynamic time warping over code sequences (Tier 4 gibbon).

    python -m benchmarks.beans_next.dtw_detection --model models/bcsc_k64_l32_median_v2.npz \
        --out results/detection_dtw/k64_l32_median_v2.json

Pooled clip features throw away temporal order. DTW keeps it: a reference and a query match if the query
contains the same *sequence* of atoms (or bands), allowing for tempo changes.

Frame representation (no labels): channels x frames from contrast_detection.channels (``bcsc`` atom
log-energies, ``recon`` BCSC reconstruction bands, ``logmel`` bands), averaged over 40 ms bins, then z-scored
per channel with the mean and sd of all background-clip frames of the task. Frame distance: cosine distance.

Two variants, both fixed before running:

* ``whole``: DTW between the whole reference and the whole query (steps (1,1), (1,0), (0,1)); score =
  -(accumulated cost / path length).
* ``event``: the reference's *event* is its 1 s window with the largest mean positive z (the part that stands
  out most from background). Subsequence DTW aligns the event anywhere in the query (free start and end);
  score = -(accumulated cost / path length) of the best end point.

Thresholds and answer rules are those of contrast_detection.py: CFAR against the task's background clips scored
in the same way (no labels), or a 5-fold CV threshold (labels). The pooled score for the shared rule is the max
over letters of each letter's score standardised by its own background null (``maxz``, declared in advance here).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

from bcsc.model import BayesianCSC
from benchmarks.beans_next.contrast_detection import N_REFS, channels, evaluate, roles
from benchmarks.beans_next.data import DEFAULT_ROOT, load_metadata

BIN = 4  # frames per bin (40 ms)
EVENT = 25  # bins (1 s)


@njit(cache=True)
def _dtw(C, subsequence):
    n, m = C.shape
    D = np.full((n, m), np.inf)
    Lp = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            if i == 0 and (subsequence or j == 0):
                D[i, j], Lp[i, j] = C[i, j], 1.0
                continue
            best, bl = np.inf, 0.0
            if i > 0 and j > 0 and D[i - 1, j - 1] < best:
                best, bl = D[i - 1, j - 1], Lp[i - 1, j - 1]
            if i > 0 and D[i - 1, j] < best:
                best, bl = D[i - 1, j], Lp[i - 1, j]
            if j > 0 and D[i, j - 1] < best:
                best, bl = D[i, j - 1], Lp[i, j - 1]
            D[i, j], Lp[i, j] = best + C[i, j], bl + 1.0
    if subsequence:
        r = D[n - 1] / Lp[n - 1]
        return r.min()
    return D[n - 1, m - 1] / Lp[n - 1, m - 1]


def dtw_score(a: np.ndarray, b: np.ndarray, subsequence: bool) -> float:
    """-(normalised DTW cost) between unit-normalised frame sequences a (n, C) and b (m, C)."""
    return -float(_dtw(np.ascontiguousarray(1.0 - a @ b.T), subsequence))


def frames(X: dict, bgs: list[str]) -> dict:
    """Binned, background-standardised frames (T_bins, C) per clip."""
    B = {}
    for p, x in X.items():
        T = x.shape[1] // BIN * BIN
        B[p] = x[:, :T].reshape(x.shape[0], -1, BIN).mean(2).T
    allb = np.concatenate([B[b] for b in bgs])
    mu, sd = allb.mean(0), allb.std(0) + 1e-6
    return {p: (v - mu) / sd for p, v in B.items()}


def _unit(F):
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)


def scores(sub, n_ref: int, X: dict, variant: str) -> dict:
    ex = [roles(ps, n_ref) for ps in sub.audio_paths]
    bgs = sorted({b for _, b, _ in ex} - {None})
    Z = frames(X, bgs)
    U = {p: _unit(v) for p, v in Z.items()}
    refs = sorted({r for rs, _, _ in ex for r in rs})
    if variant == "event":
        tmpl = {}
        for r in refs:
            sal = uniform_filter1d(np.maximum(Z[r], 0).mean(1), EVENT, mode="constant")
            t = int(np.argmax(sal[EVENT // 2 : len(sal) - (EVENT - 1) // 2]))
            tmpl[r] = U[r][t : t + EVENT]
    else:
        tmpl = {r: U[r] for r in refs}
    sub_seq = variant == "event"
    targets = sorted({q for _, _, q in ex} | set(bgs))
    sc = {(r, q): dtw_score(tmpl[r], U[q], sub_seq) for r in refs for q in targets}
    S = np.array([[sc[r, q] for r in rs] for rs, _, q in ex])
    S_null = np.array([[[sc[r, b] for b in bgs] for r in rs] for rs, _, _ in ex])
    mu, sd = S_null.mean(2), S_null.std(2) + 1e-12
    P, P_null = ((S - mu) / sd).max(1), ((S_null - mu[..., None]) / sd[..., None]).max(1)
    return dict(S=S, S_null=S_null, P=P, P_null=P_null, n_bg=len(bgs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel only)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--task", default="gibbon-fewshot-detection-balanced")
    ap.add_argument("--sources", nargs="*", default=None, help="bcsc / recon / logmel (default: bcsc recon, "
                                                                 "or logmel without --model)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sources = args.sources or (["bcsc", "recon"] if args.model else ["logmel"])
    model = BayesianCSC.load(args.model) if args.model else None
    cache_dir = args.root / "codes" / f"{args.model.stem}_median" if args.model else None
    df = load_metadata(args.root)
    sub = df[df.task == args.task]
    n_ref = N_REFS[args.task]
    paths = list(dict.fromkeys(p for ps in sub.audio_paths for p in ps))
    res: dict = {"model": str(args.model) if args.model else None, "bin_frames": BIN, "event_bins": EVENT,
                 "tasks": {args.task: {}}}
    for src in sources:
        X = channels(src, paths, model, args.root, cache_dir)
        for variant in ("whole", "event"):
            r = evaluate(sub, n_ref, scores(sub, n_ref, X, variant))
            res["tasks"][args.task][f"{src}_{variant}"] = r
            print(f"[{src}_{variant}] {json.dumps(r['diagnostics'])}")
            print("   ", {k: round(v["macro_f1"], 3) for k, v in r.items() if isinstance(v, dict) and "macro_f1" in v},
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
