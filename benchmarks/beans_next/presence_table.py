"""Presence probe with the L2 strength chosen by nested CV, for every dictionary group.

    python -m benchmarks.beans_next.presence_table

Reads results/presence_nested/*.json (evaluate.py with --tasks mammal-presence insect-presence, default
nested-CV alpha) and prints mean ± sd over seeds of accuracy and AUC per group, for posterior features alone,
posterior + log-mel and the log-mel baseline, plus the range of alphas chosen across outer folds and seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmarks.beans_next.detection_table import cell

DIR = Path("results/presence_nested")
TASKS = {"mammal": "mammal-presence", "insect": "insect-presence"}
GROUPS = {
    "K=64 L=32, 8.3 h": ["k64_l32_median_v2", "k64_l32_median_s1", "k64_l32_median_s2"],
    "K=64 L=32, 39.6 h": ["k64_l32_median_40h_b300", "k64_l32_median_40h_b300_seed1", "k64_l32_median_40h_b300_seed2"],
    "K=64 multi-scale, 8.3 h": ["k64_ms8-64_median", "k64_ms8-64_median_s1", "k64_ms8-64_median_s2"],
    "K=64 multi-scale, 39.6 h": ["k64_ms8-64_median_40h_b300", "k64_ms8-64_median_40h_b300_seed1",
                                 "k64_ms8-64_median_40h_b300_seed2"],
    "K=128 L=32, 8.3 h": ["k128_l32_median", "k128_l32_median_s1", "k128_l32_median_s2"],
    "K=128 L=32, 39.6 h": ["k128_l32_median_40h_b400", "k128_l32_median_40h_b400_seed1",
                           "k128_l32_median_40h_b400_seed2"],
    "K=128 multi-scale, 39.6 h": ["k128_ms8-64_median_40h_b400", "k128_ms8-64_median_40h_b400_seed1",
                                  "k128_ms8-64_median_40h_b400_seed2"],
}


def main() -> None:
    cols = [(k, m) for k in TASKS for m in ("accuracy", "auc")]
    head = " | ".join(f"{k} {'acc' if m == 'accuracy' else 'AUC'}" for k, m in cols)
    print(f"| Features | Dictionary | seeds | {head} | alphas chosen |")
    print("|---|---|---:|" + "---:|" * len(cols) + "---|")
    ref = json.load(open(DIR / f"{GROUPS['K=64 L=32, 8.3 h'][0]}.json"))["tasks"]
    lm = [ref[t]["logmel"] for t in TASKS.values()]
    alphas = sorted({a for r in lm for a in r["alpha"]})
    print("| log-mel stats | | | " + " | ".join(f"{ref[TASKS[k]]['logmel'][m]:.3f}" for k, m in cols)
          + f" | {alphas[0]:g}–{alphas[-1]:g} |")
    for method, label in [("bcsc", "posterior"), ("both", "posterior + log-mel")]:
        for g, stems in GROUPS.items():
            stems = [s for s in stems if (DIR / f"{s}.json").exists()]
            if not stems:
                continue
            res = [json.load(open(DIR / f"{s}.json"))["tasks"] for s in stems]
            alphas = sorted({a for r in res for t in TASKS.values() for a in r[t][method]["alpha"]})
            print(f"| {label} | {g} | {len(stems)} | " + " | ".join(
                cell([r[TASKS[k]][method][m] for r in res]) for k, m in cols) + f" | {alphas[0]:g}–{alphas[-1]:g} |")


if __name__ == "__main__":
    main()
