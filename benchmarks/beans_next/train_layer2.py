"""Learn a second-layer Bayesian CSC dictionary on the posterior code of a first-layer dictionary.

The pretraining clips are encoded with the layer-1 model (codes cached on disk), turned into layer-2
inputs (`bcsc.hierarchy.layer2_input`) and a layer-2 dictionary is learned on them, unsupervised.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from bcsc.features import encode
from bcsc.hierarchy import code_cache, layer2_input, save_layer2
from bcsc.model import BayesianCSC
import benchmarks.beans_next.data as bdata
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel


def layer1_codes(model: BayesianCSC, paths: list[str], cache_dir: Path | None) -> list[np.ndarray]:
    """Layer-1 posterior energy E[z^2] (K1, T) for each clip, encoded once and cached (float32: E[z^2] can exceed float16)."""
    out: dict[str, np.ndarray] = {}
    todo = []
    for p in paths:
        f = code_cache(cache_dir, p)
        if f is not None and f.exists():
            out[p] = np.load(f)["Ez2"].astype(np.float32)
        else:
            todo.append(p)
    if todo:
        print(f"encoding {len(todo)} clips with layer 1", flush=True)
        codes = encode(model, [load_logmel(p) for p in todo])
        for p, c in zip(todo, codes):
            out[p] = c["Ez2"]
            f = code_cache(cache_dir, p)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, Ez2=c["Ez2"].astype(np.float32))
    return [out[p] for p in paths]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer1", type=Path, required=True)
    ap.add_argument("--clips", type=Path, default=Path("results/pretrain_clips_8h.txt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hop", type=int, default=4, help="layer-1 code frames per layer-2 frame (10 ms each)")
    ap.add_argument("--atoms", type=int, default=64)
    ap.add_argument("--atom-len", type=int, default=16, help="layer-2 atom length in layer-2 frames")
    ap.add_argument("--batches", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--crop", type=int, default=100, help="layer-2 frames per training crop (100 x 40 ms = 4 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background", default="median", choices=["median", "median_rect", "pcen", "none"])
    args = ap.parse_args()
    bdata.BACKGROUND = args.background

    l1 = BayesianCSC.load(args.layer1)
    paths = [p for p in args.clips.read_text().split() if p]
    cache_dir = DEFAULT_ROOT / "codes_pretrain" / f"{args.layer1.stem}_{args.background}"
    t0 = time.time()
    E = layer1_codes(l1, paths, cache_dir)
    print(f"{len(E)} clips, layer-1 codes ready in {time.time() - t0:.0f}s", flush=True)
    X = [layer2_input({"Ez2": e}, args.hop) for e in E]
    print(f"layer-2 input: {X[0].shape[0]} channels, {sum(x.shape[1] for x in X)} frames of {args.hop * 10} ms; "
          f"fraction > 0: {np.mean([float((x > 0).mean()) for x in X]):.3f}", flush=True)
    model = BayesianCSC(args.atoms, args.atom_len, seed=args.seed)
    t0 = time.time()
    model.fit(X, crop=args.crop, batch_size=args.batch_size, n_batches=args.batches)
    print(f"trained in {time.time() - t0:.0f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_layer2(model, args.hop, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
