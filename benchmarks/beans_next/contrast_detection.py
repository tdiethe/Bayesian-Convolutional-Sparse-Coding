"""Few-shot detection by reference-vs-background contrast (Tier 4 gibbon / dcase).

    python -m benchmarks.beans_next.contrast_detection --model models/bcsc_k64_l32_median_v2.npz \
        --out results/detection_contrast/k64_l32_median_v2.json

Why: on gibbon, cosine similarity of pooled clip features to the best-matching query window has almost no
signal (AUC 0.60-0.66 for reference A, within-example rank of the true reference at chance). Gibbon calls are
faint narrow-band (about 1.2-1.8 kHz) sweeps, and the 4 s reference clips are dominated by louder birds and
insects, so whole-clip similarity matches the wrong sounds. The prompts also hand us *background* clips
("Here is the background environment"), which the similarity method ignored (it even treated them as an
extra reference).

Method (no labels):

1. Represent every clip as channels x frames: the 64 log-mel bands (``logmel``), the log posterior energy
   log(0.01 + E[z^2]) of each atom (``bcsc``), both stacked (``both``), or the 64 bands of the posterior-mean
   reconstruction sum_k d_k * E[z_k], i.e. the dictionary's denoised spectrogram (``recon``).
2. Per channel, a clip statistic f_c = max over time of the moving average over ``--win`` frames (0.5 s):
   "how strongly does this channel light up somewhere in the clip".
3. Null model: mean and sd of f_c over all background clips of the task (prompt roles, not labels).
   z_c(clip) = (f_c - mean_c) / sd_c.
4. Reference j selects channels w_c = max(z_c(ref_j), 0): the channels in which the reference stands out
   above background. The query score is s_j = sum_c w_c z_c(query) / sum_c w_c. The *pooled* score uses the
   mean reference z of the example (``w = relu(mean_j z(ref_j))``).
5. Thresholds:
   * ``cfar{q}`` (label-free, constant false-alarm rate): score every background clip of the task with the
     same weights; a reference is present if s_j exceeds the q-quantile of those null scores.
   * ``cv`` (uses labels): one global threshold chosen by 5-fold CV over examples on label-wise macro-F1,
     the protocol of evaluate.py.
   Answer rules: ``letter`` (each reference by its own score) and ``shared`` (the pooled score detects "any
   reference sound"; when it fires, all references are answered). ``shared`` suits gibbon, whose references
   are three call types of one species that the features do not separate; it is wrong in general (dcase).

``sim_*`` sources score each reference by evaluate.py's cosine similarity instead, with the same background
null and thresholds (per-example normalisation of the old method).

Diagnostics: per-letter AUC of s_j vs truth, AUC of the pooled score for "anything present", and the mean
within-example rank of true references (1 = best).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score

from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel, load_metadata
from benchmarks.beans_next.evaluate import DETECT_TASKS, LETTERS, Featurizer, _letters, label_macro_f1, set_f1

N_REFS = {"gibbon-fewshot-detection-balanced": 3, "dcase-fewshot-detection-balanced": 4}
CFAR_Q = (0.8, 0.9, 0.95)


def roles(ps: list[str], n_ref: int) -> tuple[list[str], str | None, str]:
    """(references, background clip or None, query) of one example."""
    assert len(ps) in (n_ref + 1, n_ref + 2), (len(ps), n_ref)
    return list(ps[:n_ref]), (ps[n_ref] if len(ps) == n_ref + 2 else None), ps[-1]


def channels(source: str, paths: list[str], model: BayesianCSC | None, root: Path, cache_dir: Path | None) -> dict:
    """channels x frames representation of each clip."""
    out = {p: [] for p in paths}
    if source == "recon":  # posterior-mean reconstruction sum_k d_k * E[z_k]: the model's denoised spectrogram
        specs = [load_logmel(p, root) for p in paths]
        for i in range(0, len(paths), 32):
            post = model.infer(specs[i : i + 32])
            rec = model.reconstruct(post.mu * post.valid)
            for b, p in enumerate(paths[i : i + 32]):
                out[p].append(rec[b, :, : specs[i + b].shape[1]])
        return {p: v[0] for p, v in out.items()}
    if source in ("bcsc", "both"):
        fz = Featurizer("bcsc", model, root, cache_dir=cache_dir)
        fz.prepare(paths)
        for p in paths:
            out[p].append(np.log(1e-2 + fz.codes[p]["Ez2"]))
    if source in ("logmel", "both"):
        for p in paths:
            S = load_logmel(p, root)
            if out[p]:  # align frame counts (codes have T - L_min + 1 frames)
                S = S[:, : out[p][0].shape[1]]
            out[p].append(S)
    return {p: np.concatenate(v) for p, v in out.items()}


def contrast_scores(df, n_ref: int, X: dict, win: int) -> dict:
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    f = {p: uniform_filter1d(X[p], win, axis=1, mode="nearest").max(axis=1) for p in allp}
    bgs = sorted({roles(ps, n_ref)[1] for ps in df.audio_paths} - {None})
    Fb = np.stack([f[b] for b in bgs])
    mu, sd = Fb.mean(0), Fb.std(0) + 1e-6
    z = {p: (f[p] - mu) / sd for p in allp}
    Zb = np.stack([z[b] for b in bgs])  # (n_bg, C) null sample

    def score(w, zq):
        return (zq @ w) / (w.sum() + 1e-9)

    S, S_null, P, P_null = [], [], [], []
    for ps in df.audio_paths:
        refs, _, q = roles(ps, n_ref)
        W = [np.maximum(z[r], 0) for r in refs]
        S.append([score(w, z[q]) for w in W])
        S_null.append([score(w, Zb) for w in W])
        wp = np.maximum(np.mean([z[r] for r in refs], axis=0), 0)
        P.append(score(wp, z[q]))
        P_null.append(score(wp, Zb))
    return dict(S=np.array(S), S_null=np.array(S_null), P=np.array(P), P_null=np.array(P_null), n_bg=len(bgs))


def similarity_scores(df, n_ref: int, method: str, model, root: Path, cache_dir) -> dict:
    """Cosine similarity of standardised pooled clip features (evaluate.py's detection score), with the
    background clips of the task as the null sample. All clips of a task have equal length, so evaluate.py's
    best-matching query window is the whole query clip."""
    from bcsc.features import Standardizer
    from benchmarks.beans_next.evaluate import _unit

    fz = Featurizer(method, model, root, cache_dir=cache_dir)
    allp = list(dict.fromkeys(p for ps in df.audio_paths for p in ps))
    fz.prepare(allp)
    F = np.stack([fz.clip(p) for p in allp])
    G = dict(zip(allp, _unit(Standardizer().fit(F)(F) * fz.weights)))
    bgs = sorted({roles(ps, n_ref)[1] for ps in df.audio_paths} - {None})
    Gb = np.stack([G[b] for b in bgs])
    S, S_null = [], []
    for ps in df.audio_paths:
        refs, _, q = roles(ps, n_ref)
        S.append([G[r] @ G[q] for r in refs])
        S_null.append([Gb @ G[r] for r in refs])
    S, S_null = np.array(S), np.array(S_null)
    # pooled "any reference" score: best reference; its null is the best reference per background clip
    return dict(S=S, S_null=S_null, P=S.max(1), P_null=S_null.max(1), n_bg=len(bgs))


def evaluate(df, n_ref: int, sc: dict, seed: int = 0) -> dict:
    truths = [_letters(a) for a in df.answer]
    S, P = sc["S"], sc["P"]
    labels = sorted(set().union(*truths))
    all_refs = frozenset(LETTERS[:n_ref])

    def metrics(preds):
        return {"macro_f1": label_macro_f1(truths, preds),
                "f1": float(np.mean([set_f1(t, p) for t, p in zip(truths, preds)])),
                "exact_set_accuracy": float(np.mean([t == p for t, p in zip(truths, preds)]))}

    def letter_pred(row, thr):
        return frozenset(LETTERS[j] for j in np.flatnonzero(row > thr))

    out: dict = {"n": len(truths), "n_background_clips": sc["n_bg"]}
    anyy = np.array([bool(t) for t in truths])
    diag = {f"auc_{c}": float(roc_auc_score([c in t for t in truths], S[:, LETTERS.index(c)]))
            for c in labels if 0 < sum(c in t for t in truths) < len(truths)}
    diag["auc_any_pooled"] = float(roc_auc_score(anyy, P))
    diag["auc_any_max"] = float(roc_auc_score(anyy, S.max(1)))
    diag["mean_rank_true"] = float(np.mean([(S[i] >= S[i, LETTERS.index(c)]).sum()
                                            for i, t in enumerate(truths) for c in t]))
    diag["chance_rank"] = (n_ref + 1) / 2
    out["diagnostics"] = diag
    out["always_all"] = metrics([all_refs] * len(truths))
    out["top1"] = metrics([frozenset(LETTERS[int(np.argmax(s))]) for s in S])
    for q in CFAR_Q:
        thr = np.quantile(sc["S_null"], q, axis=2)  # (n, n_ref)
        out[f"letter_cfar{q}"] = metrics([frozenset(LETTERS[j] for j in np.flatnonzero(S[i] > thr[i]))
                                          for i in range(len(S))])
        pthr = np.quantile(sc["P_null"], q, axis=1)
        out[f"shared_cfar{q}"] = metrics([all_refs if P[i] > pthr[i] else frozenset() for i in range(len(P))])
    # 5-fold CV over examples: a single global threshold, chosen on the training folds by macro-F1
    folds = np.random.default_rng(seed).permutation(len(truths)) % 5
    for name, pred in [("letter_cv", lambda i, th: letter_pred(S[i], th)),
                       ("shared_cv", lambda i, th: all_refs if P[i] > th else frozenset())]:
        vals = np.unique(np.concatenate([S.ravel(), P]))
        cand = vals[:: max(1, len(vals) // 400)]
        preds = [None] * len(truths)
        for k in range(5):
            tr = np.flatnonzero(folds != k)
            best = max(cand, key=lambda th: label_macro_f1([truths[i] for i in tr], [pred(i, th) for i in tr]))
            for i in np.flatnonzero(folds == k):
                preds[i] = pred(i, best)
        out[name] = metrics(preds)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel only)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--tasks", nargs="*", default=DETECT_TASKS)
    ap.add_argument("--sources", nargs="*", default=None, help="contrast detector on logmel / bcsc / both / recon, or "
                    "cosine similarity sim_logmel / sim_bcsc / sim_both (default: bcsc recon both sim_bcsc sim_both, "
                    "or logmel sim_logmel without --model)")
    ap.add_argument("--win", type=int, default=50, help="moving-average window in frames (10 ms)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sources = args.sources or (["bcsc", "recon", "both", "sim_bcsc", "sim_both"] if args.model else ["logmel", "sim_logmel"])
    model = BayesianCSC.load(args.model) if args.model else None
    cache_dir = args.root / "codes" / f"{args.model.stem}_median" if args.model else None
    df = load_metadata(args.root)
    res: dict = {"model": str(args.model) if args.model else None, "win": args.win, "tasks": {}}
    for t in args.tasks:
        sub = df[df.task == t]
        paths = list(dict.fromkeys(p for ps in sub.audio_paths for p in ps))
        for src in sources:
            if src.startswith("sim_"):
                sc = similarity_scores(sub, N_REFS[t], src[4:], model, args.root, cache_dir)
            else:
                sc = contrast_scores(sub, N_REFS[t], channels(src, paths, model, args.root, cache_dir), args.win)
            r = evaluate(sub, N_REFS[t], sc)
            res["tasks"].setdefault(t, {})[src] = r
            print(f"[{src}] {t}: {json.dumps(r['diagnostics'])}")
            print("   ", {k: round(v["macro_f1"], 3) for k, v in r.items() if isinstance(v, dict) and "macro_f1" in v},
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
