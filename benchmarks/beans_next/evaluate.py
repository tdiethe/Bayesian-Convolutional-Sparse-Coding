"""Evaluate Bayesian CSC features on BEANS-Next tasks that a representation can answer directly.

* Tier 4 n-way matching (crow / giant-otter / zebra / unseen-species 4-way): fully label-free.
  The answer is the reference whose pooled posterior features are most cosine-similar to the query's.
  Scored as accuracy, exactly as the benchmark scores letters.
* Tier 4 few-shot detection (gibbon / dcase): a reference is "present" when its similarity to the best
  matching window of the query exceeds a threshold.  We report the label-free top-1 rule and a
  threshold chosen by 5-fold cross-validation over examples (which uses labels of the other folds).
  Scored with the benchmark's per-example set F1 (empty vs empty = 1) and exact-set accuracy.
* Tier 2 presence (mammal / insect): logistic-regression probe on clip features, 5-fold stratified
  cross-validation (uses labels; audio-language models are evaluated zero-shot on these).

Every protocol is run with the CSC posterior features and with a non-learned baseline (per-band
mean/std/max of the same log-mel input), so the table isolates what the sparse code adds.
Features are standardised per task over all its clips (label-free).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bcsc.features import Standardizer, encode, logmel_stats, logmel_windows, pool, windows
from bcsc.model import BayesianCSC
import benchmarks.beans_next.data as bdata
import benchmarks.beans_next.data as bdata
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel, load_metadata

MATCH_TASKS = ["crow-4way", "giant-otter-4way", "zebra-4way", "unseen-species-4way"]
DETECT_TASKS = ["gibbon-fewshot-detection-balanced", "dcase-fewshot-detection-balanced"]
PRESENCE_TASKS = ["mammal-presence", "insect-presence"]
LETTERS = "ABCDEFGH"


def _unit(F):
    return F / (np.linalg.norm(F, axis=-1, keepdims=True) + 1e-9)


def _letters(ans: str) -> frozenset:
    a = ans.strip()
    return frozenset() if a.lower() == "none" else frozenset(x.strip() for x in a.split(","))


def set_f1(true: frozenset, pred: frozenset) -> float:
    if not true and not pred:
        return 1.0
    return 2 * len(true & pred) / (len(true) + len(pred))


class Featurizer:
    """Clip-level and windowed features for one method ('bcsc' or 'logmel')."""

    def __init__(self, method: str, model: BayesianCSC | None, root: Path, codes: dict | None = None):
        self.method, self.model, self.root = method, model, root
        self.codes: dict[str, dict] = {} if codes is None else codes  # shareable posterior cache
        self.encode_seconds = 0.0
        self.audio_seconds = 0.0

    def prepare(self, paths: list[str]) -> None:
        if self.method == "logmel":
            return
        todo = [p for p in dict.fromkeys(paths) if p not in self.codes]
        specs = [load_logmel(p, self.root) for p in todo]
        t0 = time.time()
        for p, c in zip(todo, encode(self.model, specs)):
            self.codes[p] = c
        self.encode_seconds += time.time() - t0
        self.audio_seconds += sum(s.shape[1] for s in specs) / 100.0

    def clip(self, p: str) -> np.ndarray:
        parts = []
        if self.method in ("bcsc", "both"):
            parts.append(pool(self.codes[p]))
        if self.method in ("logmel", "both"):
            parts.append(logmel_stats(load_logmel(p, self.root)))
        return np.concatenate(parts)

    def windows(self, p: str, n_frames: int) -> np.ndarray:
        hop = max(1, n_frames // 2)  # same window starts for both feature types
        parts = []
        if self.method in ("bcsc", "both"):
            parts.append(windows(self.codes[p], max(n_frames - self.model.L + 1, 1), hop))
        if self.method in ("logmel", "both"):
            parts.append(logmel_windows(load_logmel(p, self.root), max(n_frames, 1), hop))
        return np.concatenate(parts, axis=1)


def eval_matching(df, fz: Featurizer) -> dict:
    fz.prepare([p for ps in df.audio_paths for p in ps])
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    st = Standardizer().fit(np.stack([fz.clip(p) for p in allp]))
    correct = []
    for ps, ans in zip(df.audio_paths, df.answer):
        F = _unit(st(np.stack([fz.clip(p) for p in ps])))
        pred = LETTERS[int(np.argmax(F[:-1] @ F[-1]))]
        correct.append(pred == ans.strip())
    return {"accuracy": float(np.mean(correct)), "n": len(correct), "chance": 1.0 / (len(df.audio_paths.iloc[0]) - 1)}


def eval_detection(df, fz: Featurizer, seed: int = 0) -> dict:
    fz.prepare([p for ps in df.audio_paths for p in ps])
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    st = Standardizer().fit(np.stack([fz.clip(p) for p in allp]))
    scores, truths = [], []
    for ps, ans in zip(df.audio_paths, df.answer):
        refs = _unit(st(np.stack([fz.clip(p) for p in ps[:-1]])))
        s = []
        for j, p in enumerate(ps[:-1]):
            W = _unit(st(fz.windows(ps[-1], load_logmel(p, fz.root).shape[1])))
            s.append(float((W @ refs[j]).max()))
        scores.append(np.array(s))
        truths.append(_letters(ans))

    def predict(s, thr):
        return frozenset(LETTERS[j] for j in np.flatnonzero(s > thr))

    def metrics(preds):
        f1 = np.mean([set_f1(t, p) for t, p in zip(truths, preds)])
        acc = np.mean([t == p for t, p in zip(truths, preds)])
        return {"f1": float(f1), "exact_set_accuracy": float(acc)}

    out = {"n": len(truths)}
    out["always_none"] = metrics([frozenset()] * len(truths))
    out["top1"] = metrics([frozenset(LETTERS[int(np.argmax(s))]) for s in scores])
    # 5-fold CV threshold (fit on 4 folds by mean set-F1, apply to the held-out fold)
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(truths)) % 5
    cand = np.unique(np.concatenate(scores))
    preds = [None] * len(truths)
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        best = max(cand[:: max(1, len(cand) // 400)],
                   key=lambda th: np.mean([set_f1(truths[i], predict(scores[i], th)) for i in tr]))
        for i in np.flatnonzero(folds == f):
            preds[i] = predict(scores[i], best)
    out["cv_threshold"] = metrics(preds)
    return out


def eval_presence(df, fz: Featurizer, seed: int = 0) -> dict:
    paths = [ps[0] for ps in df.audio_paths]
    fz.prepare(paths)
    X = np.stack([fz.clip(p) for p in paths])
    y = (df.answer.str.lower().str.startswith("yes")).to_numpy().astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    from sklearn.metrics import roc_auc_score
    return {"accuracy": float(np.mean((proba > 0.5) == y)), "auc": float(roc_auc_score(y, proba)), "n": len(y)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("models/bcsc_k64_l32_median_v2.npz"))
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--tasks", nargs="*", default=MATCH_TASKS + DETECT_TASKS + PRESENCE_TASKS)
    ap.add_argument("--methods", nargs="*", default=["bcsc", "logmel", "both"],
                    help="bcsc: posterior features; logmel: baseline; both: concatenation")
    ap.add_argument("--out", type=Path, default=Path("results/beans_next.json"))
    ap.add_argument("--background", default=bdata.BACKGROUND, choices=["median", "median_rect", "none"],
                    help="front-end background removal applied to the cached raw log-mels")
    args = ap.parse_args()
    bdata.BACKGROUND = args.background

    df = load_metadata(args.root)
    model = BayesianCSC.load(args.model) if set(args.methods) - {"logmel"} else None
    results: dict = {"background": args.background, "tasks": {}}
    if model is not None:
        results.update(model=str(args.model), K=model.K, L=model.L, prior=model.prior)
    shared_codes: dict = {}
    for method in args.methods:
        fz = Featurizer(method, model if method != "logmel" else None, args.root, shared_codes)
        for t in args.tasks:
            sub = df[df.task == t]
            print(f"[{method}] {t} ({len(sub)} examples)", flush=True)
            fn = eval_matching if t in MATCH_TASKS else eval_detection if t in DETECT_TASKS else eval_presence
            r = fn(sub, fz)
            results["tasks"].setdefault(t, {})[method] = r
            print("   ", json.dumps(r), flush=True)
        if method != "logmel" and fz.audio_seconds > 0:
            results["encode_speed"] = {
                "audio_hours": fz.audio_seconds / 3600, "encode_seconds": fz.encode_seconds,
                "realtime_factor": fz.audio_seconds / max(fz.encode_seconds, 1e-9)}
            print("    encoding:", json.dumps(results["encode_speed"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
