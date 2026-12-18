"""Mean ± sd over seeds of evaluation results (results/beans_next_*.json).

    python -m benchmarks.beans_next.seed_table "8.3 h, L=32" results/beans_next_k64_l32_median_{v2,s1,s2}.json \
        -- "39.6 h, L=32" results/beans_next_k64_l32_median_40h_b300{,_seed1,_seed2}.json

Groups are separated by "--"; the first argument of each group is its label. ``--methods=a,b`` (first
argument) chooses the methods to tabulate (default ``bcsc,both``).
"""

from __future__ import annotations

import json
import sys

import numpy as np

MATCH = ["crow-4way", "giant-otter-4way", "zebra-4way", "unseen-species-4way"]


def metrics(res: dict, method: str) -> dict:
    t = res["tasks"]
    acc = {k: t[k][method]["accuracy"] for k in MATCH}
    return {
        "4-way mean": np.mean(list(acc.values())),
        "excl. zebra": np.mean([v for k, v in acc.items() if k != "zebra-4way"]),
        "zebra": acc["zebra-4way"],
        "gibbon F1": t["gibbon-fewshot-detection-balanced"][method]["cv_threshold"]["f1"],
        "dcase F1": t["dcase-fewshot-detection-balanced"][method]["cv_threshold"]["f1"],
        "mammal AUC": t["mammal-presence"][method]["auc"],
        "insect AUC": t["insect-presence"][method]["auc"],
    }


def main(argv: list[str]) -> None:
    methods = ["bcsc", "both"]
    if argv and argv[0].startswith("--methods="):
        methods = argv[0].split("=", 1)[1].split(",")
        argv = argv[1:]
    groups, cur = [], []
    for a in argv + ["--"]:
        if a == "--":
            if cur:
                groups.append((cur[0], cur[1:]))
            cur = []
        else:
            cur.append(a)
    titles = {"bcsc": "posterior features alone", "both": "posterior features + log-mel"}
    for method in methods:
        print(f"\n{titles.get(method, method)}")
        cols = None
        for label, files in groups:
            rows = [metrics(json.load(open(f)), method) for f in files]
            cols = cols or list(rows[0])
            if label == groups[0][0]:
                print("| " + " | ".join(["dictionary", "seeds"] + cols) + " |")
                print("|---|---:|" + "---:|" * len(cols))
            cells = []
            for c in cols:
                v = np.array([r[c] for r in rows])
                cells.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}")
            print(f"| {label} | {len(files)} | " + " | ".join(cells) + " |")
            print("    per seed 4-way: " + ", ".join(f"{r['4-way mean']:.3f}" for r in rows))


if __name__ == "__main__":
    main(sys.argv[1:])
