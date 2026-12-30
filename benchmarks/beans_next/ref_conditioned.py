"""Reference-conditioned dictionaries for few-shot detection (Tier 4 gibbon).

    python -m benchmarks.beans_next.ref_conditioned --model models/bcsc_k64_l32_median_v2.npz \
        --out results/detection_refcond/k64_l32_median_v2.json

Idea: a generic dictionary (trained on unrelated audio) explains the loud birds and insects in a gibbon
reference clip well, and the faint gibbon call poorly (part of it ends up in the noise term). So:

1. Encode the reference clip with the base dictionary and take the residual x - D E[z].
2. Add ``--n-new`` atoms of length ``--new-len``, seeded with the highest-energy non-overlapping residual windows,
   and fit them to the reference by VB-EM with the base atoms *frozen* (exact block solve of the M-step for the
   new atoms given the base atoms; the new atoms' slab hyperparameters are learned from their usage).
3. Score a query by how much the extended dictionary improves its evidence:
   gain = (ELBO_extended(query) - ELBO_base(query)) / number of observations.
   The extended model pays the prior cost of the extra atoms (their "off" states), so the gain is positive
   only where the new atoms explain enough of the query to be worth it.
   A second score is the posterior energy of the new atoms (max over a 0.5 s moving average, log).

No labels are used. Per letter, the extended dictionary is fitted to that letter's reference clip of the
example (``letter`` rule); for the pooled score (``shared`` rule) to all references of the example. Thresholds
and answer rules are those of contrast_detection.py (``*_maxz`` variants pool by the max over letters of
null-standardised per-letter scores instead): CFAR 0.8/0.9/0.95 against the task's background clips
scored with the same model (no labels), and a 5-fold CV threshold (labels).

``--background-atoms N`` ("adapting against the background"): before any reference is seen, N atoms are fitted
to a random half of the task's background clips and frozen. Reference atoms are then seeded from the residual
under base + background atoms, and the gain is measured against base + background atoms. Content that the
background also contains is explained away, so only what is specific to the reference can earn a gain. The
held-out half of the background clips is the CFAR null, so the null is not scored with atoms fitted to it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import uniform_filter1d

from bcsc.model import BayesianCSC, _batch
from benchmarks.beans_next.contrast_detection import N_REFS, evaluate, roles
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel, load_metadata


def extend(base: BayesianCSC, refs: list[np.ndarray], n_new: int, new_len: int, n_iter: int, seed: int = 0
           ) -> BayesianCSC:
    """Base dictionary plus ``n_new`` atoms fitted to the reference spectrograms (base atoms frozen)."""
    K0 = base.K
    m = BayesianCSC(K0 + n_new, np.concatenate([base.Lk, np.full(n_new, new_len)]), base.prior,
                    base.a0, base.b0, base.c0, base.d0, base.e0, base.f0, base.cg_steps, base.dict_ridge, seed)
    m.C = base.C
    # seed: highest-energy non-overlapping windows of the references' residual under the base dictionary
    post = base.infer(refs)
    X, _ = _batch(refs, post.mu.shape[-1])
    R = X - base.reconstruct(post.mu * post.valid)
    cands = []
    for b, x in enumerate(refs):
        e = uniform_filter1d((np.maximum(R[b, :, : x.shape[1]], 0) ** 2).sum(0), new_len, mode="constant")
        e = e[new_len // 2 : x.shape[1] - (new_len - 1) // 2]  # windows fully inside the clip
        for t in np.argsort(e)[::-1]:
            if all(bb != b or abs(t - tt) >= new_len for bb, tt, _ in cands):
                cands.append((b, int(t), float(e[t])))
            if sum(bb == b for bb, _, _ in cands) >= n_new:
                break
    cands = sorted(cands, key=lambda c: -c[2])[:n_new]
    D = np.zeros((m.K, m.C, m.L), np.float32)
    D[:K0, :, : base.L] = base.D
    for j, (b, t, _) in enumerate(cands):
        a = np.maximum(R[b, :, t : t + new_len], 0)
        D[K0 + j, :, :new_len] = a / max(np.linalg.norm(a), 1e-12)
    m.D = D
    med = lambda v: np.full(n_new, np.median(v))
    m.qa, m.qb = np.concatenate([base.qa, med(base.qa)]), np.concatenate([base.qb, med(base.qb)])
    m.qe, m.qf = np.concatenate([base.qe, med(base.qe)]), np.concatenate([base.qf, med(base.qf)])

    ks, ls = np.nonzero(m.support)
    old, new = ks < K0, ks >= K0
    d_old = m.D[ks[old], :, ls[old]].astype(np.float64)  # (n_old, C)
    for _ in range(n_iter):
        post = m.infer(refs)
        Xb, _ = _batch(refs, post.mu.shape[-1])
        m._A = m._Bstat = None
        m._accumulate(post, Xb, 0.0)
        A, B = m._A, m._Bstat
        Ann = A[np.ix_(new, new)]
        Ann = Ann + m.dict_ridge * np.trace(Ann) / len(Ann) * np.eye(len(Ann)) if np.trace(Ann) > 0 else np.eye(len(Ann))
        sol = cho_solve(cho_factor(Ann), B[new] - A[np.ix_(new, old)] @ d_old)
        Dn = np.zeros((n_new, m.L, m.C))
        Dn[ks[new] - K0, ls[new]] = sol
        Dn = Dn.transpose(0, 2, 1)
        nrm = np.sqrt((Dn**2).sum(axis=(1, 2), keepdims=True))
        keep = nrm[:, 0, 0] > 1e-9
        m.D[K0:][keep] = (Dn[keep] / nrm[keep]).astype(np.float32)
        # learn the new atoms' slab hyperparameters from their usage on the references
        g = (post.pip * post.valid)[:, K0:].sum(axis=(0, 2))
        e2 = post.energy[:, K0:].sum(axis=(0, 2))
        n = np.broadcast_to(post.valid, post.pip.shape)[:, K0:].sum(axis=(0, 2)).astype(float)
        m.qa[K0:], m.qb[K0:] = m.a0 + 0.5 * g, m.b0 + 0.5 * e2 + 1e-6
        m.qe[K0:], m.qf[K0:] = m.e0 + g, m.f0 + n - g
    return m


def clip_scores(m: BayesianCSC, specs: dict, K0: int, win: int) -> dict:
    """Per clip: ELBO per observation, and log max-window energy of atoms K0.. (the new atoms)."""
    out, items = {}, list(specs.items())
    for i in range(0, len(items), 32):
        chunk = items[i : i + 32]
        post = m.infer([x for _, x in chunk], compute_elbo="per_signal")
        for b, (p, x) in enumerate(chunk):
            e = post.energy[b, K0:, : x.shape[1]].sum(0) if m.K > K0 else np.zeros(1)
            out[p] = (float(post.elbo[-1][b]) / x.size, float(np.log(1e-3 + uniform_filter1d(e, win).max())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--task", default="gibbon-fewshot-detection-balanced")
    ap.add_argument("--n-new", type=int, default=4)
    ap.add_argument("--new-len", type=int, default=32)
    ap.add_argument("--n-iter", type=int, default=20)
    ap.add_argument("--win", type=int, default=50)
    ap.add_argument("--background-atoms", type=int, default=0,
                    help="first add this many atoms fitted to half of the task's background clips (frozen); the "
                         "reference atoms then only gain where they explain more than the background does. The other "
                         "half of the background clips is the CFAR null")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base = BayesianCSC.load(args.model)
    df = load_metadata(args.root)
    sub = df[df.task == args.task]
    n_ref = N_REFS[args.task]
    ex = [roles(ps, n_ref) for ps in sub.audio_paths]
    bgs = sorted({b for _, b, _ in ex} - {None})
    t0 = time.time()
    n_bg_fit = 0
    if args.background_atoms:
        # deterministic split: even positions fit the background atoms, odd positions are the held-out null
        order = np.random.default_rng(0).permutation(len(bgs))
        bg_fit = [bgs[i] for i in order[::2]]
        bgs = sorted(bgs[i] for i in order[1::2])
        n_bg_fit = len(bg_fit)
        K_generic = base.K
        base = extend(base, [load_logmel(b, args.root) for b in bg_fit], args.background_atoms, args.new_len,
                      args.n_iter)
        print(f"  {args.background_atoms} background atoms fitted to {n_bg_fit} clips "
              f"(model K {K_generic} -> {base.K})  {time.time() - t0:.0f}s", flush=True)
    targets = sorted({q for _, _, q in ex} | set(bgs))
    specs = {p: load_logmel(p, args.root) for p in targets}
    base_sc = clip_scores(base, specs, base.K, args.win)
    # one extended dictionary per distinct reference set (single references for "letter", all for "shared")
    ref_sets = sorted({(r,) for refs, _, _ in ex for r in refs} | {tuple(refs) for refs, _, _ in ex})
    ext = {}
    for i, rs in enumerate(ref_sets):
        m = extend(base, [load_logmel(r, args.root) for r in rs], args.n_new * len(rs), args.new_len, args.n_iter)
        sc = clip_scores(m, specs, base.K, args.win)
        ext[rs] = {p: (sc[p][0] - base_sc[p][0], sc[p][1]) for p in targets}
        print(f"  reference set {i + 1}/{len(ref_sets)} ({len(rs)} clips)  {time.time() - t0:.0f}s", flush=True)

    res = {"model": str(args.model), "n_new": args.n_new, "new_len": args.new_len, "n_iter": args.n_iter,
           "win": args.win, "n_reference_sets": len(ref_sets), "background_atoms": args.background_atoms,
           "n_background_fit": n_bg_fit, "n_background_null": len(bgs), "tasks": {args.task: {}}}
    for k, name in [(0, "elbo_gain"), (1, "new_atom_energy")]:
        S = np.array([[ext[(r,)][q][k] for r in refs] for refs, _, q in ex])
        S_null = np.array([[[ext[(r,)][b][k] for b in bgs] for r in refs] for refs, _, _ in ex])
        P = np.array([ext[tuple(refs)][q][k] for refs, _, q in ex])
        P_null = np.array([[ext[tuple(refs)][b][k] for b in bgs] for refs, _, _ in ex])
        np.savez(args.out.with_name(args.out.stem + f"_{name}_scores.npz"), S=S, S_null=S_null, P=P, P_null=P_null)
        # "maxz" pooled score: max over letters of each letter's score standardised by its background null
        # (added after seeing that the dictionary adapted to all references at once pools poorly)
        mu, sd = S_null.mean(2), S_null.std(2) + 1e-12
        Pz, Pz_null = ((S - mu) / sd).max(1), ((S_null - mu[..., None]) / sd[..., None]).max(1)
        for variant, (p, pn) in [(name, (P, P_null)), (name + "_maxz", (Pz, Pz_null))]:
            r = evaluate(sub, n_ref, dict(S=S, S_null=S_null, P=p, P_null=pn, n_bg=len(bgs)))
            res["tasks"][args.task][variant] = r
            print(f"[{variant}] {json.dumps(r['diagnostics'])}")
            print("   ", {k2: round(v["macro_f1"], 3) for k2, v in r.items() if isinstance(v, dict) and "macro_f1" in v},
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
