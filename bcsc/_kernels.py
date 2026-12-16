"""Compiled inner loop of the spike-and-slab E-step: windowed greedy coordinate ascent (CAVI).

Time is cut into windows of L code positions.  Visiting a window means: pick the coefficient whose
optimal closed-form update increases the ELBO most, apply it, and patch the residual correlations
c = D^T r of all atoms at the 2L-1 neighbouring positions with the atom cross-Gram Omega.  Every
update is an exact coordinate step, so the ELBO never decreases.

Parallelism and work avoidance:
* An update in window w touches c only in windows w-1, w, w+1, so windows w and w+3 never share data.
  Windows are 3-coloured and all windows of one colour (over every signal of the batch) are visited
  in parallel: a single long recording parallelises as well as a batch of short ones.
* A window is revisited only if its own c changed since its last visit (dirty flags); after the
  first sweep almost all windows are clean.
* Multi-scale atoms (lengths L_k <= L, zero-padded to L): windows keep length L, which bounds every
  pairwise interaction, but each atom is scanned only at its own valid positions (n_valid is (B, K)),
  and the patch of c_{k'} after an update of atom k only covers the lags [jlo, jhi) where the two
  supports can overlap (Omega is exactly zero elsewhere), so short atoms cost proportionally less.
* For a coefficient that is switched off (gamma = 0) the gain is softplus(A - log(1 - pi)), monotone in
  u^2, so a precomputed threshold on u^2 rejects nearly all of them without any exp/log.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def _gain(u, g, mm, dn, bb, v, logv_term, El1p, Ea, Ela, Elp):
    mstar = bb * u * v
    A = logv_term + 0.5 * mstar * mstar / v
    if A > El1p:
        e = np.exp(El1p - A)
        fstar = A + np.log1p(e)
        gnew = 1.0 / (1.0 + e)
    else:
        e = np.exp(A - El1p)
        fstar = El1p + np.log1p(e)
        gnew = e / (1.0 + e)
    if g > 0.0:
        ent = g * np.log(g)
        if g < 1.0:
            ent += (1.0 - g) * np.log(1.0 - g)
        fcur = (bb * u * g * mm - 0.5 * (bb * dn + Ea) * g * (mm * mm + v)
                + 0.5 * g * (1.0 + Ela + np.log(v)) + g * Elp + (1.0 - g) * El1p - ent)
    else:
        fcur = El1p
    return fstar - fcur, gnew, mstar


@njit(cache=True)
def _visit(b, w, cpad, Ez, gam, m, n_valid, bb, v, dn, Ea, Ela, Elp, El1p, logv, u2min, Om, jlo, jhi, L,
           max_rep, tol):
    K = Ez.shape[1]
    t_lo = w * L
    n = 0
    for rep in range(max_rep):
        best = tol
        bk = -1
        bt = -1
        bg = 0.0
        bm = 0.0
        for k in range(K):
            for t in range(t_lo, min(t_lo + L, n_valid[b, k])):
                g = gam[b, k, t]
                u = cpad[b, k, t + L - 1] + dn[k] * Ez[b, k, t]
                if g == 0.0 and u * u <= u2min[b, k]:
                    continue
                gain, gnew, mstar = _gain(u, g, m[b, k, t], dn[k], bb[b], v[b, k], logv[b, k], El1p[k],
                                          Ea[k], Ela[k], Elp[k])
                if gain > best:
                    best, bk, bt, bg, bm = gain, k, t, gnew, mstar
        if bk < 0:
            break
        delta = bg * bm - Ez[b, bk, bt]
        gam[b, bk, bt] = bg
        m[b, bk, bt] = bm
        Ez[b, bk, bt] = bg * bm
        for k2 in range(K):  # c_{k'}[t + tau] -= delta * Omega[k, k', tau]
            for j in range(jlo[bk, k2], jhi[bk, k2]):
                cpad[b, k2, bt + j] -= delta * Om[bk, k2, j]
        n += 1
    return n


@njit(cache=True, parallel=True)
def greedy_cavi(cpad, Ez, gam, m, n_valid, bb, v, dn, Ea, Ela, Elp, El1p, Om, jlo, jhi, L, n_sweeps, max_rep,
                tol):
    """In-place sweeps.  cpad: (B,K,Tp+2L-2) correlations with L-1 margins; Ez, gam, m: (B,K,Tp);
    n_valid: (B,K) number of valid code positions per atom; bb: (B,) tempered E[beta]; v: (B,K) slab
    variances; dn, Ea, Ela, Elp, El1p: (K,); Om: (K,K,2L-1); jlo, jhi: (K,K) non-zero lag range of Om.
    Returns the total number of updates."""
    B, K, Tp = Ez.shape
    nW = np.empty(B, np.int64)
    for b in range(B):
        nW[b] = (n_valid[b].max() + L - 1) // L
    Wmax = max(int(nW.max()), 1)
    logv = np.empty((B, K))
    u2min = np.empty((B, K))
    for b in range(B):
        for k in range(K):
            logv[b, k] = Elp[k] + 0.5 * (Ela[k] + np.log(v[b, k]))
            # gamma = 0: gain = softplus(A - El1p) > tol  <=>  A - El1p > log(expm1(tol))
            thr = np.log(np.expm1(tol)) + El1p[k] - logv[b, k]
            u2min[b, k] = max(thr, 0.0) * 2.0 / (bb[b] * bb[b] * v[b, k])
    dirty = np.ones((B, Wmax + 2), np.int64)  # dirty[b, w + 1]: window w changed since last visit
    total = 0
    for sweep in range(n_sweeps):
        changed = np.zeros(B * Wmax, np.int64)
        for color in range(3):
            nc = (Wmax - color + 2) // 3
            for i in prange(B * nc):
                b = i // nc
                w = color + 3 * (i % nc)
                if w >= nW[b] or dirty[b, w + 1] == 0:
                    continue
                dirty[b, w + 1] = 0
                n = _visit(b, w, cpad, Ez, gam, m, n_valid, bb, v, dn, Ea, Ela, Elp, El1p, logv, u2min,
                           Om, jlo, jhi, L, max_rep, tol)
                if n > 0:
                    changed[b * Wmax + w] = n
                    dirty[b, w] = 1  # neighbours' (and own) correlations changed
                    dirty[b, w + 1] = 1
                    dirty[b, w + 2] = 1
        s = changed.sum()
        total += s
        if s == 0:
            break
    return total


@njit(cache=True, parallel=True)
def full_cavi(cpad, Ez, gam, m, n_valid, bb, v, dn, Ea, Ela, Elp, El1p, Om, jlo, jhi, L, n_sweeps, max_rep,
              tol):
    """Reference: textbook mean-field CAVI, sequentially updating *every* coefficient each sweep
    (parallel over signals only).  Same fixed points as ``greedy_cavi``; used for benchmarking."""
    B, K, Tp = Ez.shape
    total = 0
    for sweep in range(n_sweeps):
        for b in prange(B):
            T = n_valid[b].max()
            for t in range(T):
                for k in range(K):
                    if t >= n_valid[b, k]:
                        continue
                    logv = Elp[k] + 0.5 * (Ela[k] + np.log(v[b, k]))
                    u = cpad[b, k, t + L - 1] + dn[k] * Ez[b, k, t]
                    gain, gnew, mstar = _gain(u, gam[b, k, t], m[b, k, t], dn[k], bb[b], v[b, k], logv,
                                              El1p[k], Ea[k], Ela[k], Elp[k])
                    delta = gnew * mstar - Ez[b, k, t]
                    gam[b, k, t] = gnew
                    m[b, k, t] = mstar
                    Ez[b, k, t] = gnew * mstar
                    if delta != 0.0:
                        for k2 in range(K):
                            for j in range(jlo[k, k2], jhi[k, k2]):
                                cpad[b, k2, t + j] -= delta * Om[k, k2, j]
        total += 1
    return total
