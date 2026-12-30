"""Does the presence probe overfit as the feature dimension grows (192 for K = 64, 384 for K = 128)?

    python -m benchmarks.beans_next.probe_check models/bcsc_k64_*.npz models/bcsc_k128_*.npz --out results/probe_check.json
    python -m benchmarks.beans_next.probe_check --table      # mean ± sd over seeds per cell, alpha 10 vs 100

For mammal- and insect-presence, with the features and protocol of evaluate.py (methods bcsc and both, plus the
log-mel baseline once under the key "logmel"; 5-fold stratified CV, fixed folds), report for each L2 strength alpha the training-fold AUC, the held-out (CV) AUC,
and the CV AUC after reducing the features to their first 64 principal components (fit inside each fold).
evaluate.py used a fixed alpha = 10 until it switched to a nested-CV choice (see presence_table.py). Posterior codes come from the code cache written by evaluate.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

import benchmarks.beans_next.data as bdata
from bcsc.features import Standardizer
from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_metadata
from benchmarks.beans_next.evaluate import PRESENCE_TASKS, Featurizer

ALPHAS = [1.0, 10.0, 100.0, 1000.0]
GROUPS = {
    "K=64 L=32, 8.3 h": ["bcsc_k64_l32_median_v2", "bcsc_k64_l32_median_s1", "bcsc_k64_l32_median_s2"],
    "K=64 L=32, 39.6 h": ["bcsc_k64_l32_median_40h_b300", "bcsc_k64_l32_median_40h_b300_seed1",
                          "bcsc_k64_l32_median_40h_b300_seed2"],
    "K=64 multi-scale, 8.3 h": ["bcsc_k64_ms8-64_median", "bcsc_k64_ms8-64_median_s1", "bcsc_k64_ms8-64_median_s2"],
    "K=64 multi-scale, 39.6 h": ["bcsc_k64_ms8-64_median_40h_b300", "bcsc_k64_ms8-64_median_40h_b300_seed1",
                                 "bcsc_k64_ms8-64_median_40h_b300_seed2"],
    "K=128 L=32, 8.3 h": ["bcsc_k128_l32_median", "bcsc_k128_l32_median_s1", "bcsc_k128_l32_median_s2"],
    "K=128 L=32, 39.6 h": ["bcsc_k128_l32_median_40h_b400", "bcsc_k128_l32_median_40h_b400_seed1",
                           "bcsc_k128_l32_median_40h_b400_seed2"],
    "K=128 multi-scale, 39.6 h": ["bcsc_k128_ms8-64_median_40h_b400", "bcsc_k128_ms8-64_median_40h_b400_seed1",
                                  "bcsc_k128_ms8-64_median_40h_b400_seed2"],
}


def table(path: Path) -> None:
    r = json.loads(path.read_text())
    cell = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
    cols = [(t, a) for t in PRESENCE_TASKS for a in ("10", "100")]
    print("| Features | Cell | dim | " + " | ".join(f"{t.split('-')[0]} AUC α={a}" for t, a in cols) + " |")
    print("|---|---|---:|" + "---:|" * len(cols))
    lm = r["logmel"]["logmel"]
    print(f"| log-mel | | {lm['dim']} | " + " | ".join(f"{lm[t][f'full_alpha{a}']['cv_auc']:.3f}" for t, a in cols) + " |")
    for meth, label in [("bcsc", "posterior"), ("both", "posterior + log-mel")]:
        for g, stems in GROUPS.items():
            rs = [r[s][meth] for s in stems if s in r and meth in r[s]]
            if rs:
                print(f"| {label} | {g} ({len(rs)}) | {rs[0]['dim']} | " + " | ".join(
                    cell([x[t][f"full_alpha{a}"]["cv_auc"] for x in rs]) for t, a in cols) + " |")


def check(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    out = {}
    for a in ALPHAS:
        for name, make in [("full", lambda: LogisticRegression(alpha=a, max_iter=5000)),
                           ("pca64", lambda: make_pipeline(PCA(64, random_state=0),
                                                           LogisticRegression(alpha=a, max_iter=5000)))]:
            proba, train_auc = np.zeros(len(y)), []
            for tr, te in folds:
                clf = make().fit(X[tr], y[tr])
                proba[te] = clf.predict_proba(X[te])[:, 1]
                train_auc.append(roc_auc_score(y[tr], clf.predict_proba(X[tr])[:, 1]))
            out[f"{name}_alpha{a:g}"] = {"train_auc": float(np.mean(train_auc)),
                                          "cv_auc": float(roc_auc_score(y, proba))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", type=Path)
    ap.add_argument("--table", action="store_true", help="print the per-cell summary of --out and exit")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/probe_check.json"))
    args = ap.parse_args()
    if args.table:
        return table(args.out)
    bdata.BACKGROUND = "median"
    df = load_metadata(args.root)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    jobs = [("logmel", None, "logmel")] if "logmel" not in results else []
    jobs += [(m.stem, m, meth) for m in args.models for meth in ["bcsc", "both"]
             if meth not in results.get(m.stem, {})]
    codes: dict = {}
    for key, m, meth in jobs:
        model = BayesianCSC.load(m) if m is not None else None
        if m is not None and codes.get("_model") != m:
            codes = {"_model": m}
        cache = None if m is None else args.root / "codes" / f"{m.stem}_median"
        fz = Featurizer(meth, model, args.root, codes, cache)
        res = {}
        for t in PRESENCE_TASKS:
            sub = df[df.task == t]
            paths = [ps[0] for ps in sub.audio_paths]
            fz.prepare(paths)
            X = np.stack([fz.clip(p) for p in paths])
            X = Standardizer().fit(X)(X) * fz.weights
            y = sub.answer.str.lower().str.startswith("yes").to_numpy().astype(int)
            res["dim"] = X.shape[1]
            res[t] = check(X, y)
            print(key, meth, t, json.dumps({k: round(v["cv_auc"], 3) for k, v in res[t].items()}), flush=True)
        results.setdefault(key, {})[meth] = res
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
