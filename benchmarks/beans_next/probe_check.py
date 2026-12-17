"""Does the presence probe overfit as the feature dimension grows (192 for K = 64, 384 for K = 128)?

    python -m benchmarks.beans_next.probe_check models/bcsc_k64_*.npz models/bcsc_k128_*.npz --out results/probe_check.json

For mammal- and insect-presence, with the features and protocol of evaluate.py (posterior features alone, 5-fold
stratified CV, fixed folds), report for each L2 strength alpha the training-fold AUC, the held-out (CV) AUC,
and the CV AUC after reducing the features to their first 64 principal components (fit inside each fold).
evaluate.py uses alpha = 10. Posterior codes come from the code cache written by evaluate.py.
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
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/probe_check.json"))
    args = ap.parse_args()
    bdata.BACKGROUND = "median"
    df = load_metadata(args.root)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for m in args.models:
        model = BayesianCSC.load(m)
        fz = Featurizer("bcsc", model, args.root, None, args.root / "codes" / f"{m.stem}_median")
        res = {"dim": None}
        for t in PRESENCE_TASKS:
            sub = df[df.task == t]
            paths = [ps[0] for ps in sub.audio_paths]
            fz.prepare(paths)
            X = np.stack([fz.clip(p) for p in paths])
            X = Standardizer().fit(X)(X) * fz.weights
            y = sub.answer.str.lower().str.startswith("yes").to_numpy().astype(int)
            res["dim"] = X.shape[1]
            res[t] = check(X, y)
            print(m.stem, t, json.dumps({k: round(v["cv_auc"], 3) for k, v in res[t].items()}), flush=True)
        results[m.stem] = res
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
