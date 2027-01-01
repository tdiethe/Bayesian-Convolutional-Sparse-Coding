"""Do the scores recognise the sounds, or the conditions they were recorded in?  Two checks on stored results.

    python -m benchmarks.beans_next.shortcuts "results/learned_tasks/cosine_k64_*.json::both" \
        "results/learned_tasks/same_source_k64_*.json::both+corr" --out results/learned_tasks/shortcuts.json

Recipes are written as for ``paired.py`` (``FILES::METHOD``); the first one is the reference of the differences.

* DCASE few-shot detection.  The clips come from five recording projects, which their file names give away, and a
  reference that occurs in the query nearly always comes from the query's project.  The *project rule* answers every
  reference from the query's project and knows nothing else.  For each recipe (threshold from cross-validation) we
  report its difference to that rule, the share of references on which the two agree, and the shares of right, wrong
  and other projects' references that pass (also at the label-free threshold).  Two measures compare right and wrong
  references *within* the query's project, where the rule is blind: the AUC over all queries, which is what one
  threshold can use, and how often a right reference beats a wrong one of the same query.  The difference to the first
  recipe has intervals over examples and over the recordings of the queries.
* Presence.  The label depends on the archive of the clip (Xeno-canto or iNaturalist).  For each recipe we report the AUC
  over all pairs of a positive and a negative clip, and over the pairs from one archive.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from benchmarks.beans_next.data import load_metadata
from benchmarks.beans_next.evaluate import LETTERS, PRESENCE_TASKS, _letters
from benchmarks.beans_next.paired import (auc_within, bootstrap_weights, interval, load_runs, predictions, weighted_auc,
                                          weighted_macro_f1)

DCASE = "dcase-fewshot-detection-balanced"
RULE = "cv_threshold_macro"
PROJECTS = {"_unit": "songbirds", "BUK": "BUK", "dcase_MK": "meerkats", "sp4f1": "jackdaws"}


def recording(file_name: str) -> str:
    """Name of the recording from which a DCASE clip was cut: NAME.START_END.wav."""
    return re.sub(r"\.\d+_\d+\.wav$", "", file_name)


def project(file_name: str) -> str:
    """Recording project of a DCASE clip, from the name of its recording."""
    return next((v for k, v in PROJECTS.items() if k in file_name), "hyenas")  # h1 and y1; a1, e1 and n1 are named alike


def references(d) -> dict[str, np.ndarray]:
    """One entry per reference of each prompt: its example and letter, is it right, is it from the query's project?"""
    rows = [(i, j, LETTERS[j] in _letters(r.answer), project(r.source_audio_ids[j]) == project(r.source_audio_ids[-1]))
            for i, r in enumerate(d.itertuples())
            for j in range(len(r.audio_paths) - (2 if r.meta.get("has_background") else 1))]  # a background clip is no reference
    return dict(zip(("example", "letter", "right", "same"), map(np.array, zip(*rows))))


def wins(s: np.ndarray, f: dict[str, np.ndarray], n: int) -> np.ndarray:
    """(2, n): per example, the pairs of a right and a wrong reference from the query's project in which the right one
    has the higher score s (ties count half), and the number of such pairs."""
    out = np.zeros((2, n))
    for e in np.unique(f["example"]):
        r, x = (s[(f["example"] == e) & f["same"] & (f["right"] == c)] for c in (True, False))
        out[:, e] = ((r[:, None] > x) + 0.5 * (r[:, None] == x)).sum(), len(r) * len(x)
    return out


def detection(d, recipes: list[str], n_boot: int = 2000) -> dict[str, dict]:
    """The project rule, and every recipe against it, on the examples d of the DCASE task."""
    f, w = references(d), bootstrap_weights(np.arange(len(d)), n_boot)
    w_rec = bootstrap_weights(np.array([recording(s[-1]) for s in d.source_audio_ids]), n_boot)
    right, same, pairs = f["right"], f["same"], list(zip(f["example"], f["letter"]))
    truth = ["".join(sorted(_letters(a))) for a in d.answer]
    own = ["".join(LETTERS[j] for (i, j), s in zip(pairs, same) if i == e and s) for e in range(len(d))]
    rule, base = weighted_macro_f1(truth, own, w), None
    kinds = dict(right=right, right_from_project=right & same, wrong_from_project=~right & same, other_projects=~same)
    out = {"project rule": dict(macro_f1=interval(rule), references=len(pairs), right=int(right.sum()),
                                right_from_project=int((right & same).sum()), wrong_from_project=int((~right & same).sum()))}
    for recipe in recipes:
        runs, _ = load_runs(DCASE, recipe)
        assert all(r["answers"] == truth for r in runs), "the run covers other examples"
        f1, f1_rec = (np.mean([weighted_macro_f1(truth, predictions(r, RULE), v) for r in runs], axis=0) for v in (w, w_rec))
        S = [np.array([r["scores"][i][j] for i, j in pairs]) for r in runs]
        within = np.mean([weighted_auc(s[same], right[same].astype(int), w[:, f["example"][same]]) for s in S], axis=0)
        ranked = np.mean([(w @ won) / (w @ compared) for won, compared in (wins(s, f, len(d)) for s in S)], axis=0)
        passed = {k: np.array([[LETTERS[j] in predictions(r, k)[i] for i, j in pairs] for r in runs])
                  for k in (RULE, "reference_null") if k in runs[0]}
        base = base or (f1, f1_rec, within, ranked)
        out[recipe] = dict(macro_f1=interval(f1), vs_first=interval(f1, base[0]), vs_first_by_recording=interval(f1_rec, base[1]),
                           vs_rule=interval(f1, rule), agreement=float((passed[RULE] == same).mean()),
                           passing={k: {name: float(p[:, m].mean()) for name, m in kinds.items()} for k, p in passed.items()},
                           auc_within_project=interval(within), auc_within_project_vs_first=interval(within, base[2]),
                           wins_within_query=interval(ranked), wins_within_query_vs_first=interval(ranked, base[3]))
    return out


def presence(d, task: str, recipes: list[str], n_boot: int = 2000) -> dict[str, dict]:
    """AUC over all pairs and over pairs from one archive, on the examples d of a presence task."""
    archive, w = np.array([str(s[0]) for s in d.source_datasets]), bootstrap_weights(np.arange(len(d)), n_boot)
    y, base = d.answer.str.lower().str.startswith("yes").to_numpy().astype(int), None
    out = {"positive clips by archive": {a: [int(y[archive == a].sum()), int((archive == a).sum())] for a in np.unique(archive)}}
    for recipe in recipes:
        P = [np.array(r["probabilities"]) for r in load_runs(task, recipe)[0]]
        s = dict(auc=np.mean([weighted_auc(p, y, w) for p in P], axis=0),
                 auc_within_archive=np.mean([auc_within(p, y, w, archive) for p in P], axis=0))
        base = base or s
        out[recipe] = {k: dict(value=interval(v), vs_first=interval(v, base[k])) for k, v in s.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recipes", nargs="+", metavar="FILES::METHOD")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    df = load_metadata()
    table = {DCASE: detection(df[df.task == DCASE], args.recipes)}
    table |= {t: presence(df[df.task == t], t, args.recipes) for t in PRESENCE_TASKS}
    for task, rows in table.items():
        print(task)
        for name, row in rows.items():
            print(f"  {name}")
            for k, v in row.items():
                print(f"      {k}: " + json.dumps(json.loads(json.dumps(v), parse_float=lambda x: round(float(x), 3))))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
