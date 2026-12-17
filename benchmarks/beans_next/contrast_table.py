"""Summarise results/detection_contrast/*.json (written by contrast_detection.py) as markdown tables.

    python -m benchmarks.beans_next.contrast_table

Mean ± sd over dictionary seeds for each source and answer rule, with the log-mel baseline (no dictionary,
a single deterministic run) and the trivial answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DIR = Path("results/detection_contrast")
TASKS = {"gibbon": "gibbon-fewshot-detection-balanced", "dcase": "dcase-fewshot-detection-balanced"}
GROUPS = {
    "L=32": ["k64_l32_median_v2", "k64_l32_median_s1", "k64_l32_median_s2"],
    "multi-scale": ["k64_ms8-64_median", "k64_ms8-64_median_s1", "k64_ms8-64_median_s2"],
}
SOURCES = {"logmel": "contrast, log-mel", "bcsc": "contrast, BCSC atom energies",
           "recon": "contrast, BCSC reconstruction", "both": "contrast, atom energies + log-mel",
           "sim_logmel": "cosine similarity, log-mel", "sim_bcsc": "cosine similarity, BCSC",
           "sim_both": "cosine similarity, BCSC + log-mel"}
RULES = {"shared_cfar0.9": "shared, CFAR 0.9 (no labels)", "letter_cfar0.9": "per letter, CFAR 0.9 (no labels)",
         "top1": "top-1 (no labels)", "shared_cv": "shared, CV threshold", "letter_cv": "per letter, CV threshold"}


def cell(vals) -> str:
    v = np.array(vals)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def load(stem):
    return json.load(open(DIR / f"{stem}.json"))["tasks"]


def main() -> None:
    lm = load("logmel")
    print("| Scores | Answer rule | dictionaries | gibbon macro-F1 | dcase macro-F1 |")
    print("|---|---|---|---:|---:|")
    print("| always all references | | | " + " | ".join(f"{lm[t]['logmel']['always_all']['macro_f1']:.3f}"
                                                        for t in TASKS.values()) + " |")
    for src, name in SOURCES.items():
        for rule, rname in RULES.items():
            if src.startswith("logmel") or src == "sim_logmel":
                print(f"| {name} | {rname} | none | " + " | ".join(
                    f"{lm[t][src][rule]['macro_f1']:.3f}" for t in TASKS.values()) + " |")
                continue
            for g, stems in GROUPS.items():
                res = [load(s) for s in stems]
                print(f"| {name} | {rname} | {g} ×{len(stems)} | " + " | ".join(
                    cell([r[t][src][rule]["macro_f1"] for r in res]) for t in TASKS.values()) + " |")
    print()
    print("Diagnostics (AUC of the pooled score for 'any reference present'; AUC of reference A's score; "
          "mean within-example rank of true references, chance 2.0 / 2.5):")
    print()
    print("| Scores | dictionaries | gibbon AUC any | gibbon AUC A | gibbon rank | dcase AUC any | dcase rank |")
    print("|---|---|---:|---:|---:|---:|---:|")
    keys = [("gibbon", "auc_any_pooled"), ("gibbon", "auc_A"), ("gibbon", "mean_rank_true"),
            ("dcase", "auc_any_pooled"), ("dcase", "mean_rank_true")]
    for src, name in SOURCES.items():
        groups = {"none": ["logmel"]} if "logmel" in src else {f"{g} ×3": s for g, s in GROUPS.items()}
        for g, stems in groups.items():
            res = [load(s) for s in stems]
            print(f"| {name} | {g} | " + " | ".join(
                cell([r[TASKS[t]][src]["diagnostics"][k] for r in res]) for t, k in keys) + " |")


if __name__ == "__main__":
    main()
