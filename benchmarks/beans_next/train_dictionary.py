"""Learn a Bayesian CSC dictionary on a pretraining corpus of BEANS-Next clips.

The corpus (see README) is drawn from tasks that are *not* evaluated and excludes every clip that
shares a source recording with an evaluated task; no labels are used.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, default=DEFAULT_ROOT / "pretrain_clips.txt")
    ap.add_argument("--out", type=Path, default=Path("models/bcsc_k64_l32.npz"))
    ap.add_argument("--atoms", type=int, default=64)
    ap.add_argument("--atom-len", type=int, default=32)
    ap.add_argument("--prior", default="spike_slab", choices=["spike_slab", "ard"])
    ap.add_argument("--batches", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = [p for p in args.clips.read_text().split() if p]
    specs = [load_logmel(p) for p in paths]
    print(f"{len(specs)} clips, {sum(s.shape[1] for s in specs) / 100 / 3600:.2f} h of audio")
    model = BayesianCSC(args.atoms, args.atom_len, prior=args.prior, seed=args.seed)
    t0 = time.time()
    model.fit(specs, crop=args.crop, batch_size=args.batch_size, n_batches=args.batches)
    print(f"trained in {time.time() - t0:.0f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
