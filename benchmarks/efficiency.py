"""ELBO vs wall-clock: windowed greedy CAVI (ours) vs textbook sequential mean-field CAVI.

Both optimise the same spike-and-slab ELBO with the same model, data and hyperparameter schedule
(rounds of coordinate updates, each followed by the exact q(beta) update); only the order and
selection of coordinate updates differ.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("models/bcsc_k64_l32.npz"))
    ap.add_argument("--clips", type=Path, default=DEFAULT_ROOT / "pretrain_clips.txt")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("results/efficiency.json"))
    args = ap.parse_args()

    model = BayesianCSC.load(args.model)
    rng = np.random.default_rng(0)
    paths = [p for p in args.clips.read_text().split() if p]
    batch = []
    for i in rng.permutation(len(paths)):
        s = load_logmel(paths[i], background="median_rect")  # the model in results/efficiency.json
        if s.shape[1] >= args.crop:
            t = rng.integers(0, s.shape[1] - args.crop + 1)
            batch.append(s[:, t : t + args.crop])
        if len(batch) == args.n:
            break
    model.infer(batch[:2], n_rounds=1, engine="greedy")  # JIT warm-up
    model.infer(batch[:2], n_rounds=1, n_sweeps=1, engine="full")
    out = {}
    configs = {"greedy": [dict(n_rounds=r, n_sweeps=8) for r in (1, 2, 3, 4, 6, 8, 12)],
               "full": [dict(n_rounds=r, n_sweeps=1) for r in (1, 2, 3, 4, 6, 8)]}
    for engine, cfgs in configs.items():
        out[engine] = []
        for cfg in cfgs:
            t0 = time.time()
            post = model.infer(batch, engine=engine, compute_elbo=True, **cfg)
            dt = time.time() - t0
            # time the run without ELBO bookkeeping
            t0 = time.time()
            model.infer(batch, engine=engine, **cfg)
            dt = time.time() - t0
            rec = dict(cfg, seconds=dt, elbo=post.elbo[-1], active=int((post.pip > 0.5).sum()))
            out[engine].append(rec)
            print(engine, json.dumps(rec), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
