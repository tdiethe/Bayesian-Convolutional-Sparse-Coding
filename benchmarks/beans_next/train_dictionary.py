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
import benchmarks.beans_next.data as bdata
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, default=DEFAULT_ROOT / "pretrain_clips.txt")
    ap.add_argument("--out", type=Path, default=Path("models/bcsc_k64_l32_median_v2.npz"))
    ap.add_argument("--atoms", type=int, default=64)
    ap.add_argument("--atom-len", type=int, default=32)
    ap.add_argument("--atom-lens", type=int, nargs="*", default=None,
                    help="multi-scale dictionary: split the atoms evenly over these lengths (frames)")
    ap.add_argument("--prior", default="spike_slab", choices=["spike_slab", "ard"])
    ap.add_argument("--batches", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nu", type=float, default=None,
                    help="Student-t likelihood with nu degrees of freedom (default: Gaussian)")
    ap.add_argument("--forget-memory", type=float, default=None,
                    help="after annealing, grow the M-step memory by one batch per batch up to this many batches "
                         "(default: fixed forgetting factor 0.9, i.e. ~10 batches)")
    ap.add_argument("--background", default=bdata.BACKGROUND, choices=["median", "median_rect", "pcen", "none"],
                    help="front-end background removal applied to the cached raw log-mels")
    args = ap.parse_args()
    bdata.BACKGROUND = args.background

    paths = [p for p in args.clips.read_text().split() if p]
    specs = [load_logmel(p) for p in paths]
    print(f"{len(specs)} clips, {sum(s.shape[1] for s in specs) / 100 / 3600:.2f} h of audio")
    lens = args.atom_len
    if args.atom_lens:
        assert args.atoms % len(args.atom_lens) == 0, "--atoms must be divisible by the number of lengths"
        lens = np.repeat(args.atom_lens, args.atoms // len(args.atom_lens))
        print(f"multi-scale atoms: {args.atoms // len(args.atom_lens)} each of lengths {args.atom_lens}")
    model = BayesianCSC(args.atoms, lens, prior=args.prior, seed=args.seed, nu=args.nu)
    if args.nu:
        print(f"Student-t likelihood, nu = {args.nu:g}")
    t0 = time.time()
    if args.forget_memory:
        print(f"M-step memory grows to {args.forget_memory:g} batches after annealing")
    model.fit(specs, crop=args.crop, batch_size=args.batch_size, n_batches=args.batches,
              forget_memory=args.forget_memory)
    print(f"trained in {time.time() - t0:.0f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
