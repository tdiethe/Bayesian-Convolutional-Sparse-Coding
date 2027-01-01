"""Dev-set tables averaged over dictionary seeds, from the files written by benchmarks.beans_next.devset.

    python -m benchmarks.beans_next.devset_table "default" results/devset/k64_l32_median_{v2,s1,s2}.json
    python -m benchmarks.beans_next.devset_table "64 atoms, 8.3 h" results/devset/k64_l32_median_{v2,s1,s2}.json \
        -- "mixed lengths" results/devset/k64_ms8-64_median{,_s1,_s2}.json

Groups of files are separated by "--"; the first argument of each group is its label.  One group gives the table of
feature sets and matching methods, and the differences between them.  Several groups compare dictionaries in the
same-source space: each with the first group, and with the same matcher on the log-mel features alone (what the code adds).

Options come first.  ``--contrast="128 atoms:5-1,6-3"`` also averages the difference between the 5th and the 1st group and
that between the 6th and the 3rd.

Some dev recordings also occur in the corpora the dictionaries were trained on (``results/devset_shared_rows.json``, by
corpus list, written by ``devset.py --shared-rows``).  ``--without=pretrain_clips_40h`` leaves the recordings of that
list out as queries; it contains those of the other two lists.

Scores are first averaged over the seeds of a group, recording by recording.  Brackets are 95% bootstrap intervals over
species, and differences are paired by recording.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from benchmarks.beans_next.devset import bootstrap, load

FEATURES = {"logmel": "log-mel statistics", "bcsc": "sparse code", "both": "code + log-mel statistics",
            "logmel+corr": "log-mel statistics + band correlations", "both+corr": "all three"}
PREVIOUS = "both, whole-clip cosine"  # the recipe before the learned space
SHARED = Path("results/devset_shared_rows.json")  # {corpus list: rows of the dev set that share a recording with it}
LOGMEL = "results/devset/logmel.json"  # the matcher without a dictionary
CONTRASTS = [  # (what, row, minus row)
    ("learned space instead of cosine, all three", "both+corr, same-source", "both+corr, cosine"),
    ("correlations added to log-mel statistics, cosine", "logmel+corr, cosine", "logmel, cosine"),
    ("correlations added to log-mel statistics", "logmel+corr, same-source", "logmel, same-source"),
    ("code added to all log-mel features", "both+corr, same-source", "logmel+corr, same-source"),
    ("code instead of log-mel statistics", "bcsc, same-source", "logmel, same-source"),
    ("same-source pairs instead of whitening, all three", "both+corr, same-source", "both+corr, whitened"),
    ("everything against the previous recipe", "both+corr, same-source", PREVIOUS),
]
POOLS = {"class": "same class", "genus": "same genus", "session": "other session"}


def seed_average(files: list[str], skip: list[int] = ()) -> dict[str, np.ndarray]:
    """Per-recording scores of every row that all files have, averaged over the files; NaN for the recordings in ``skip``."""
    runs = []
    for f in files:
        with open(f) as fh:
            runs.append({k: np.array([np.nan if v is None else v for v in r], float)
                         for k, r in json.load(fh)["per_query"].items()})
    out = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0] if all(k in r for r in runs)}
    for v in out.values():
        v[list(skip)] = np.nan
    return out


def interval(t: tuple[float, float, float]) -> str:
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*t)


def feature_table(rows: dict[str, np.ndarray], species: np.ndarray) -> None:
    how = ["whole-clip cosine", "cosine", "whitened", "same-source"]
    print("| features | " + " | ".join(how) + " | vs previous recipe | same-source, same-genus confusers |")
    print("|---|" + "---:|" * (len(how) + 2))
    for src, label in FEATURES.items():
        m = [np.nanmean(rows[f"{src}, {h} / class"]) for h in how]
        d = bootstrap(rows[f"{src}, same-source / class"], species, rows[f"{PREVIOUS} / class"])
        print(f"| {label} | " + " | ".join(f"{v:.3f}" for v in m) + f" | {interval(d)} | "
              f"{np.nanmean(rows[f'{src}, same-source / genus']):.3f} |")
    print()
    for what, a, b in CONTRASTS:
        d = [f"{name} {interval(bootstrap(rows[f'{a} / {p}'], species, rows[f'{b} / {p}']))}" for p, name in POOLS.items()]
        print(f"{what}: " + "; ".join(d))


def matched_difference(rows: list[dict[str, np.ndarray]], row: str, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Difference between two groups, recording by recording, averaged over pairs of groups (counted from 1)."""
    return np.mean([rows[i - 1][row] - rows[j - 1][row] for i, j in pairs], axis=0)


def dictionary_table(groups: list[tuple[str, list[str]]], species: np.ndarray, skip: list[int] = (),
                     contrasts: dict[str, list[tuple[int, int]]] | None = None) -> None:
    runs = [seed_average(files, skip) for _, files in groups]
    logmel = seed_average([LOGMEL], skip)
    for src, pool in (("both+corr", "class"), ("bcsc", "class"), ("both", "class"), ("both+corr", "genus"), ("both+corr", "session")):
        row, alone = f"{src}, same-source / {pool}", f"logmel+corr, same-source / {pool}"
        print(f"\n{FEATURES[src]}, {POOLS[pool]}\n| dictionary | seeds | score | vs {groups[0][0]} | vs all log-mel features |\n"
              "|---|---:|---:|---:|---:|")
        for i, ((label, files), rows) in enumerate(zip(groups, runs)):
            d = interval(bootstrap(rows[row], species, runs[0][row])) if i else ""
            print(f"| {label} | {len(files)} | {np.nanmean(rows[row]):.3f} | {d} | "
                  f"{interval(bootstrap(rows[row], species, logmel[alone]))} |")
        for what, pairs in (contrasts or {}).items():
            print(f"{what}, mean of {len(pairs)} pairs: {interval(bootstrap(matched_difference(runs, row, pairs), species))}")


def main(argv: list[str]) -> None:
    skip: list[int] = []
    contrasts: dict[str, list[tuple[int, int]]] = {}
    while argv and argv[0].startswith(("--without=", "--contrast=")):
        option, value = argv[0].split("=", 1)
        if option == "--without":
            skip = json.loads(SHARED.read_text())[value]
        else:
            what, pairs = value.rsplit(":", 1)
            contrasts[what] = [tuple(map(int, p.split("-"))) for p in pairs.split(",")]
        argv = argv[1:]
    groups, cur = [], []
    for a in argv + ["--"]:
        if a != "--":
            cur.append(a)
        elif cur:
            groups.append((cur[0], cur[1:]))
            cur = []
    if not groups or not all(files for _, files in groups):
        raise SystemExit(__doc__)
    species = load()["species"]
    if len(groups) == 1:
        rows = seed_average(groups[0][1], skip)
        if f"{PREVIOUS} / class" not in rows:
            raise SystemExit("these files hold no whole-clip rows (written by devset.py): compare them with another group")
        feature_table(rows, species)
    else:
        dictionary_table(groups, species, skip, contrasts)


if __name__ == "__main__":
    main(sys.argv[1:])
