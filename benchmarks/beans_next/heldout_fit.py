"""How well does a dictionary model audio it was not trained on?

For each evaluated BEANS-Next task, take fixed random 4 s crops of its clips (whole clips if shorter),
run the E-step and report the explained variance 1 - ||x - D * E[z]||^2 / ||x||^2, the inferred noise SNR (E[beta] vs signal power)
and the fraction of active coefficients (gamma > 0.5).  The same crops are used for every model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import benchmarks.beans_next.data as bdata
from bcsc.model import BayesianCSC, _batch
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel, load_metadata, task_paths
from benchmarks.beans_next.evaluate import DETECT_TASKS, MATCH_TASKS, PRESENCE_TASKS


def crops(paths: list[str], n: int, crop: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for p in rng.choice(paths, size=min(n, len(paths)), replace=False):
        x = load_logmel(p)
        if x.shape[1] < 64:  # too short to hold an atom with context
            continue
        t = rng.integers(0, max(1, x.shape[1] - crop + 1))
        out.append(x[:, t : t + crop])  # clips shorter than the crop are used whole
    return out


def fit_stats(model: BayesianCSC, xs: list[np.ndarray], batch: int = 32) -> dict:
    num = den = act = pos = 0.0
    snr = []
    for i in range(0, len(xs), batch):
        b = xs[i : i + batch]
        post = model.infer(b)
        X, _ = _batch(b, post.mu.shape[-1])
        R = X - model.reconstruct(post.mu * post.valid)
        num += float((R**2).sum())
        den += float((X**2).sum())
        act += float(((post.pip > 0.5) * post.valid).sum())
        pos += float(np.broadcast_to(post.valid, post.pip.shape).sum())
        snr += list(10 * np.log10(np.array([(x**2).mean() for x in b]) * post.beta))
    return {"explained_var": 1 - num / den, "snr_db": float(np.mean(snr)), "active": act / pos, "n": len(xs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=128, help="crops per task")
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background", default="median")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    bdata.BACKGROUND = args.background
    df = load_metadata(DEFAULT_ROOT)
    tasks = MATCH_TASKS + DETECT_TASKS + PRESENCE_TASKS
    data = {t: crops(task_paths(df, [t]), args.n, args.crop, args.seed) for t in tasks}
    res = {}
    for m in args.models:
        model = BayesianCSC.load(m)
        res[m.stem] = {t: fit_stats(model, xs) for t, xs in data.items()}
        ev = np.mean([r["explained_var"] for r in res[m.stem].values()])
        print(f"{m.stem}: mean explained variance {ev:.4f}", flush=True)
        for t, r in res[m.stem].items():
            print(f"  {t:36s} EV {r['explained_var']:.4f}  SNR {r['snr_db']:5.2f} dB  active {r['active']:.4f}",
                  flush=True)
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
