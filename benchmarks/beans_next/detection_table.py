"""Label-wise macro-F1 (the BEANS-Next detection metric) for dictionaries rescored on gibbon and DCASE.

    python -m benchmarks.beans_next.detection_table

Reads results/detection_macro_f1/*.json (written by evaluate.py with --tasks for the two detection tasks)
and prints mean ± sd over seeds for each dictionary group, plus the log-mel baseline and trivial answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DIR = Path("results/detection_macro_f1")
TASKS = {"gibbon": "gibbon-fewshot-detection-balanced", "dcase": "dcase-fewshot-detection-balanced"}
GROUPS = {
    "L=32, 8.3 h": ["k64_l32_median_v2", "k64_l32_median_s1", "k64_l32_median_s2"],
    "L=32, 39.6 h": ["k64_l32_median_40h_b300", "k64_l32_median_40h_b300_seed1", "k64_l32_median_40h_b300_seed2"],
    "multi-scale, 8.3 h": ["k64_ms8-64_median", "k64_ms8-64_median_s1", "k64_ms8-64_median_s2"],
    "multi-scale, 39.6 h": ["k64_ms8-64_median_40h_b300", "k64_ms8-64_median_40h_b300_seed1",
                            "k64_ms8-64_median_40h_b300_seed2"],
    "L=64, 8.3 h": ["k64_l64_median", "k64_l64_median_s1", "k64_l64_median_s2"],
    "K=128, 8.3 h": ["k128_l32_median", "k128_l32_median_s1", "k128_l32_median_s2"],
    "K=128, 39.6 h": ["k128_l32_median_40h_b400", "k128_l32_median_40h_b400_seed1", "k128_l32_median_40h_b400_seed2"],
    "K=128, 39.6 h, 1910 batches": ["k128_l32_median_40h"],
    "K=128 multi-scale, 39.6 h": ["k128_ms8-64_median_40h_b400", "k128_ms8-64_median_40h_b400_seed1",
                                  "k128_ms8-64_median_40h_b400_seed2"],
}


def cell(vals) -> str:
    v = np.array(vals)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def main() -> None:
    ref = json.load(open(DIR / "k64_l32_median_v2.json"))["tasks"]
    print("| Answer / features | seeds | gibbon macro-F1 | dcase macro-F1 |")
    print("|---|---:|---:|---:|")
    for rule in ["always_none", "always_all"]:
        print(f"| {rule.replace('_', ' ')} | | " + " | ".join(
            f"{ref[t]['logmel'][rule]['macro_f1']:.3f}" for t in TASKS.values()) + " |")
    for rule, label in [("top1", "top-1"), ("cv_threshold_macro", "CV threshold")]:
        print(f"| log-mel stats, {label} | | " + " | ".join(
            f"{ref[t]['logmel'][rule]['macro_f1']:.3f}" for t in TASKS.values()) + " |")
    for method, suffix in [("bcsc", ""), ("both", " + log-mel")]:
        for rule, label in [("top1", "top-1"), ("cv_threshold_macro", "CV threshold")]:
            for g, stems in GROUPS.items():
                stems = [s for s in stems if (DIR / f"{s}.json").exists()]
                if not stems:
                    continue
                res = [json.load(open(DIR / f"{s}.json"))["tasks"] for s in stems]
                print(f"| {g}{suffix}, {label} | {len(stems)} | " + " | ".join(
                    cell([r[t][method][rule]["macro_f1"] for r in res]) for t in TASKS.values()) + " |")


if __name__ == "__main__":
    main()
