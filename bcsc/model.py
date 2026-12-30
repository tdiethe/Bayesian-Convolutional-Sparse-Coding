r"""Variational Bayesian convolutional sparse coding (VB-CSC), FFT-domain implementation.

Generative model for a multichannel signal x_b \in R^{C x N_b} (e.g. C mel bands, N_b frames):

    x_b = \sum_k d_k \circledast z_{bk} + e_b,       e_b ~ N(0, beta_b^{-1} I),   beta_b ~ Gamma(c0, d0)

with atoms d_k \in R^{C x L} (point-estimated, unit norm: VB-EM for the dictionary) and one of two
sparse priors on the codes:

``prior="spike_slab"`` (default)
    z_{bkt} = s_{bkt} w_{bkt},  s ~ Bernoulli(pi_k),  w ~ N(0, alpha_k^{-1}),
    pi_k ~ Beta(e0, f0),  alpha_k ~ Gamma(a0, b0)          (per-atom rate and scale, learned)
    q(z_i) = gamma_i N(m_i, v) + (1 - gamma_i) delta_0.
``prior="ard"``
    z_{bkt} ~ N(0, alpha_{bkt}^{-1}),  alpha_{bkt} ~ Gamma(a0, b0)  (Student-t; q(z_i) = N(mu_i, s_i)).

Noise: Gaussian by default. With ``nu`` set (spike-slab only) the likelihood is Student-t, as a scale mixture
e_bcn ~ N(0, (beta_b lambda_bcn)^{-1}), lambda ~ Gamma(nu/2, nu/2), with q(lambda) updated in closed form. Per-cell
precisions break the convolutional Gram the greedy E-step relies on, so each round bounds the weighted quadratic by
an unweighted one on surrogate data (see ``_infer_ss``); the existing sweeps then maximise a lower bound on the
Student-t ELBO that is tight at the current fit, and the dictionary M-step uses the same surrogate.

Why the two engines are fast
----------------------------
Both keep every operator in the Fourier domain and restrict codes to "valid" positions
t \in [0, N_b - L] (each atom lies fully inside the observed window).  With zero padding to any FFT
length P >= N_b the circular convolution is then *exactly* the linear model: no masks, no wrap-around.

* ARD: under a factorised q(z) the ELBO is quadratic in all means jointly, so the optimal means solve
  one ridge system (beta D^T D + diag alpha) mu = beta D^T x.  A few warm-started Jacobi-preconditioned
  conjugate-gradient steps (D^T D applied as a per-frequency K x K product) increase the ELBO
  monotonically and update all coefficients at once.  Very fast, but per-coefficient ARD shrinks
  weakly (its fixed point alpha = S^2/(Q^2 - S) keeps any coefficient with Q^2 > S), so dictionary
  learning under it tends to stall: slightly wrong atoms plus many small coefficients fit the data.
* Spike-and-slab: genuinely sparse (each coefficient pays the Occam factor sqrt(alpha / (beta + alpha))),
  but the ELBO is no longer jointly quadratic and parallel mean-field updates of overlapping
  coefficients diverge.  We run *exact* coordinate ascent (CAVI) and make it cheap:
    - keep the correlations c = D^T r of the residual with every atom at every position;
    - the ELBO gain of the optimal update of each coefficient is closed form, so all gains are scored
      in one vectorised pass;
    - time is split into windows of length L; in each step the best coefficient of every other window
      is updated.  Coefficients >= L apart do not interact, so these updates are exact and parallel;
    - c is patched locally with the K x K x (2L-1) cross-Gram of the atoms (cost O(K L) per update),
      and recomputed exactly by FFT once per round.
  This is greedy (Gauss-Southwell) CAVI: each step costs O(B K T), the ELBO increases monotonically,
  and the work concentrates on the few coefficients that matter, which is what sparsity buys.

Multi-scale atoms: ``atom_len`` may be a sequence of per-atom lengths L_k <= L = max_k L_k.  Every atom
is stored zero-padded to L (support [0, L_k)), and codes of atom k live at its own valid positions
t \in [0, N_b - L_k].  A code there touches only observed frames, so the zero-padded FFT model stays
exact.  The greedy E-step keeps windows of length L (L bounds every pairwise interaction) but patches
c only over the lags where two atoms can overlap, and the dictionary M-step solves only for the
sum_k L_k supported coefficients, so the support constraint is exact.

Dictionary update (both priors): the expected normal equations reduce to K x K cross-correlations of
E[z] at lags |tau| < L plus the posterior variances on the diagonal, computed by FFT, accumulated over
minibatches with a forgetting factor (online VB-EM) and solved with one (KL x KL) Cholesky and C
right-hand sides.  The per-atom hyperparameters (pi_k, alpha_k) are updated from accumulated
statistics in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft
from scipy.linalg import cho_factor, cho_solve
from scipy.special import betaln, digamma, expit, gammaln, xlogy

_LOG2PI = float(np.log(2 * np.pi))


@dataclass
class Posterior:
    """Variational posterior for a batch of signals (arrays (B, K, P) unless noted)."""

    mu: np.ndarray  # E[z]
    s: np.ndarray  # Var[z]
    pip: np.ndarray  # posterior inclusion probability (spike-slab) / well-determinedness 1-alpha*s (ARD)
    beta: np.ndarray  # E[beta]  (B,)
    valid: np.ndarray  # (B, K, P) bool, code support (per atom: t <= N_b - L_k)
    lengths: np.ndarray  # (B,) observed lengths N_b
    elbo: list[float] = field(default_factory=list)
    # Student-t likelihood only: the surrogate data and precision of the last E-step round (see _infer_ss);
    # the dictionary M-step uses them in place of (x, E[beta]).
    target: np.ndarray | None = None  # (B, C, P)
    beta_eff: np.ndarray | None = None  # (B,)

    @property
    def energy(self) -> np.ndarray:
        """E[z^2] (zero outside the support)."""
        return (self.mu**2 + self.s) * self.valid


def _batch(signals: list[np.ndarray], P: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([x.shape[1] for x in signals])
    P = P or sfft.next_fast_len(int(lengths.max()), real=True)
    X = np.zeros((len(signals), signals[0].shape[0], P), np.float32)
    for b, x in enumerate(signals):
        X[b, :, : x.shape[1]] = x
    return X, lengths


def _gamma_kl_terms(a0, b0, a, b):
    """E_q[log p] + H[q] for p = Gamma(a0, b0), q = Gamma(a, b) (rate parametrisation)."""
    El, E = digamma(a) - np.log(b), a / b
    return a0 * np.log(b0) - gammaln(a0) + (a0 - 1) * El - b0 * E + a - np.log(b) + gammaln(a) + (1 - a) * digamma(a)


def _beta_kl_terms(e0, f0, e, f):
    """E_q[log p] + H[q] for p = Beta(e0, f0), q = Beta(e, f)."""
    Elp, El1p = digamma(e) - digamma(e + f), digamma(f) - digamma(e + f)
    logp = -betaln(e0, f0) + (e0 - 1) * Elp + (f0 - 1) * El1p
    ent = betaln(e, f) - (e - 1) * digamma(e) - (f - 1) * digamma(f) + (e + f - 2) * digamma(e + f)
    return logp + ent


class BayesianCSC:
    def __init__(
        self,
        n_atoms: int = 64,
        atom_len=32,
        prior: str = "spike_slab",
        a0: float = 1e-6,
        b0: float = 1e-6,
        c0: float = 1e-6,
        d0: float = 1e-6,
        e0: float = 1.0,
        f0: float = 1.0,
        cg_steps: int = 5,
        dict_ridge: float = 1e-3,
        seed: int = 0,
        nu: float | None = None,
    ):
        assert prior in ("spike_slab", "ard")
        Lk = np.broadcast_to(np.asarray(atom_len, np.int64), (n_atoms,)).copy()
        assert Lk.min() >= 1
        self.K, self.L, self.Lk, self.prior = n_atoms, int(Lk.max()), Lk, prior
        self.a0, self.b0, self.c0, self.d0, self.e0, self.f0 = a0, b0, c0, d0, e0, f0
        self.cg_steps = cg_steps
        self.dict_ridge = dict_ridge
        self.rng = np.random.default_rng(seed)
        self.D: np.ndarray | None = None  # (K, C, L)
        self.C: int | None = None
        # q(alpha_k) = Gamma(qa, qb), q(pi_k) = Beta(qe, qf): set in init_dictionary
        self.qa = self.qb = self.qe = self.qf = None
        self._A = self._Bstat = self._hyp = None  # running sufficient statistics
        self.temperature = 1.0  # likelihood tempering used by the spike-slab E-step during annealed fitting
        # noise model: None = Gaussian; a number = Student-t with nu degrees of freedom (spike-slab E-step only)
        self.nu = None if nu is None else float(nu)

    # ------------------------------------------------------------------ atom supports
    @property
    def min_len(self) -> int:
        return int(self.Lk.min())

    @property
    def support(self) -> np.ndarray:
        """(K, L) bool: atom k is supported on frames [0, L_k)."""
        return np.arange(self.L)[None, :] < self.Lk[:, None]

    def n_valid(self, lengths) -> np.ndarray:
        """(B, K) number of valid code positions of each atom in signals of the given lengths."""
        return np.maximum(np.asarray(lengths)[:, None] - self.Lk[None, :] + 1, 0).astype(np.int64)

    def _valid(self, lengths, P) -> np.ndarray:
        return np.arange(P)[None, None, :] < self.n_valid(lengths)[:, :, None]  # (B,K,P)

    def _lag_bounds(self):
        """Omega[k, k', j] can be non-zero only for j in [L - L_k', L - 1 + L_k)."""
        lo = np.broadcast_to(self.L - self.Lk[None, :], (self.K, self.K))
        hi = np.broadcast_to(self.L - 1 + self.Lk[:, None], (self.K, self.K))
        return np.ascontiguousarray(lo, np.int64), np.ascontiguousarray(hi, np.int64)

    # ------------------------------------------------------------------ FFT-domain operators
    def _fft_ops(self, P: int):
        Dpad = np.zeros((self.K, self.C, P), np.float32)
        Dpad[:, :, : self.L] = self.D
        Dhat = np.ascontiguousarray(np.moveaxis(sfft.rfft(Dpad, axis=-1, workers=-1), -1, 0))  # (F,K,C)
        G = Dhat @ Dhat.conj().transpose(0, 2, 1)  # (F,K,K): G[k,k'] = sum_c D_kc conj(D_k'c)
        return Dhat, G

    @staticmethod
    def _rfft(x):  # (B,K,P) -> (F,K,B)
        return np.moveaxis(sfft.rfft(x, axis=-1, workers=-1), (0, 2), (2, 0))

    @staticmethod
    def _irfft(xh, P):  # (F,K,B) -> (B,K,P)
        return sfft.irfft(np.moveaxis(xh, (2, 0), (0, 2)), n=P, axis=-1, workers=-1).astype(np.float32)

    def _DtD(self, v, G, P):
        return self._irfft(G.conj() @ self._rfft(v), P)

    def _Dt(self, X, Dhat, P):
        """D^T x: correlation of every atom with x at every shift. (B,C,P) -> (B,K,P)."""
        return self._irfft(Dhat.conj() @ self._rfft(X), P)

    def reconstruct(self, mu, Dhat=None):
        P = mu.shape[-1]
        if Dhat is None:
            Dhat, _ = self._fft_ops(P)
        return self._irfft(Dhat.transpose(0, 2, 1) @ self._rfft(mu), P)  # (B,C,P)

    def atom_xcorr(self) -> np.ndarray:
        """Omega[k, k', tau + L - 1] = sum_{c,l} d_k'[c,l] d_k[c,l+tau],  |tau| < L.  (K, K, 2L-1)"""
        P = sfft.next_fast_len(2 * self.L, real=True)
        Dhat, G = self._fft_ops(P)
        R = sfft.irfft(G, n=P, axis=0)  # R[tau, k, k'] = sum_n d_k'[n] d_k[n + tau]
        lags = np.arange(-(self.L - 1), self.L)
        Om = np.ascontiguousarray(R[lags % P].transpose(1, 2, 0)).astype(np.float32)
        if (self.Lk < self.L).any():  # exact zeros where two atoms cannot overlap (removes FFT round-off)
            lo, hi = self._lag_bounds()
            j = np.arange(2 * self.L - 1)
            Om *= (j[None, None, :] >= lo[:, :, None]) & (j[None, None, :] < hi[:, :, None])
        return Om

    # ------------------------------------------------------------------ hyperparameter expectations
    def _hyper_expectations(self):
        Ea = self.qa / self.qb
        Ela = digamma(self.qa) - np.log(self.qb)
        Elp = digamma(self.qe) - digamma(self.qe + self.qf)
        El1p = digamma(self.qf) - digamma(self.qe + self.qf)
        return [np.asarray(v, np.float64)[None, :, None] for v in (Ea, Ela, Elp, El1p)]

    # ------------------------------------------------------------------ E-step
    def infer(self, signals, **kw) -> Posterior:
        """Variational posterior over codes for a list of (C, N_b) signals."""
        return self._infer_ss(signals, **kw) if self.prior == "spike_slab" else self._infer_ard(signals, **kw)

    def _infer_ss(
        self,
        signals,
        n_rounds: int = 6,
        n_sweeps: int = 8,
        max_rep: int = 2,
        learn_hyper: bool = False,
        compute_elbo: bool = False,
        tol: float = 1e-3,
        engine: str = "greedy",
    ) -> Posterior:
        from ._kernels import full_cavi, greedy_cavi

        sweep_fn = greedy_cavi if engine == "greedy" else full_cavi

        X, lengths = _batch(signals)
        X0 = X  # the observed data; X becomes the surrogate data in Student-t rounds
        B, C, P = X.shape
        K, L = self.K, self.L
        Dhat, _ = self._fft_ops(P)
        student = self.nu is not None and self.prior == "spike_slab"
        if student:
            D2pad = np.zeros((K, C, P), np.float32)
            D2pad[:, :, :L] = self.D**2
            D2hat = np.ascontiguousarray(np.moveaxis(sfft.rfft(D2pad, axis=-1, workers=-1), -1, 0))
            obs = (np.arange(P)[None, :] < lengths[:, None])[:, None, :]  # (B,1,P) observed frames
        lam_max = np.ones(B)
        Om = self.atom_xcorr().astype(np.float64)  # (K,K,2L-1)
        dn = (self.D.astype(np.float64) ** 2).sum(axis=(1, 2))
        n_valid = self.n_valid(lengths)  # (B,K)
        valid = np.arange(P)[None, None, :] < n_valid[:, :, None]
        jlo, jhi = self._lag_bounds()
        n_obs = (lengths * C).astype(np.float64)

        gam = np.zeros((B, K, P))
        m = np.zeros((B, K, P))
        Ez = np.zeros((B, K, P))
        cpad = np.zeros((B, K, P + 2 * (L - 1)))  # c = D^T r with L-1 margins on both sides
        xx = (X.astype(np.float64) ** 2).sum(axis=(1, 2))
        beta = 10.0 * n_obs / np.maximum(xx, 1e-12)  # start at 10 dB SNR
        elbos: list[float] = []

        def residual_stats(v):
            """Exact c = D^T (x - D E[z]) by FFT, and E||x - Dz||^2 per signal."""
            R = X - self.reconstruct(Ez.astype(np.float32), Dhat)  # X: data, or surrogate data (Student-t)
            cpad[:, :, L - 1 : L - 1 + P] = self._Dt(R, Dhat, P) * valid
            varz = (gam * (m**2 + v[:, :, None]) - Ez**2) * valid
            return (R.astype(np.float64) ** 2).sum(axis=(1, 2)) + (varz * dn[None, :, None]).sum(axis=(1, 2))

        def cell_err(v):
            """Per-cell E[(x - Dz)^2] under q(z): squared mean residual + sum_k Var[z_k] * d_k^2 (by FFT)."""
            A0 = self.reconstruct(Ez.astype(np.float32), Dhat)
            varz = np.maximum(gam * (m**2 + v[:, :, None]) - Ez**2, 0) * valid
            Vz = self._irfft(D2hat.transpose(0, 2, 1) @ self._rfft(varz.astype(np.float32)), P)
            return A0, ((X0 - A0).astype(np.float64) ** 2 + np.maximum(Vz, 0)) * obs

        for rnd in range(n_rounds):
            Ea, Ela, Elp, El1p = (np.asarray(a, np.float64)[0, :, 0] for a in self._hyper_expectations())
            if student and rnd > 0:
                # q(lambda_cn) = Gamma((nu + 1) / 2, (nu + beta E[e^2]) / 2). The weighted quadratic
                # sum lam (x - a)^2 is bounded by lam_max * sum (x~ - a)^2 + const, x~ = w x + (1 - w) a0,
                # w = lam / lam_max, tight at the current fit a0: the Gaussian sweeps on x~ at precision
                # beta * lam_max maximise a lower bound on the Student-t ELBO (round 0 stays Gaussian).
                v = 1.0 / (self.temperature * beta[:, None] * lam_max[:, None] * dn[None, :] + Ea[None, :])
                A0, E2 = cell_err(v)
                # tempered like the rest of the likelihood: near-uniform weights while annealing, so structure
                # the dictionary has not learned yet is not discarded as outliers
                lam = (self.nu + 1.0) / (self.nu + self.temperature * beta[:, None, None] * E2)
                lam_max = np.where(obs, lam, 0).max(axis=(1, 2))
                w = lam / lam_max[:, None, None]
                X = np.where(obs, w * X0 + (1.0 - w) * A0, 0).astype(np.float32)
            bb = self.temperature * beta * lam_max  # tempered likelihood (annealing); 1 = exact VB
            v = 1.0 / (bb[:, None] * dn[None, :] + Ea[None, :])  # optimal slab variances (B,K)
            residual_stats(v)
            sweep_fn(cpad, Ez, gam, m, n_valid, bb, v, dn, Ea, Ela, Elp, El1p, Om, jlo, jhi, L, n_sweeps, max_rep,
                     tol)
            # ---- exact CAVI updates of q(beta) and (optionally) the global q(alpha), q(pi)
            Eerr = residual_stats(v)
            if student and rnd > 0:
                _, E2 = cell_err(v)
                Eerr = (lam * E2).sum(axis=(1, 2))  # E[sum lam (x - Dz)^2] with the observed data
            beta = (self.c0 + 0.5 * n_obs) / (self.d0 + 0.5 * Eerr)
            if learn_hyper:
                self._update_slab_hyper(*self._ss_stats(gam, m, v[:, :, None], valid))
            if compute_elbo:
                Ea, Ela, _, _ = (np.asarray(a, np.float64)[0, :, 0] for a in self._hyper_expectations())
                v = 1.0 / (self.temperature * beta[:, None] * dn[None, :] + Ea[None, :])
                Eerr = residual_stats(v)
                elbos.append(self._elbo_ss(gam, m, v[:, :, None], valid, beta, Eerr, n_obs, learn_hyper,
                                           per_signal=compute_elbo == "per_signal"))

        varz = np.maximum(gam * (m**2 + v[:, :, None]) - Ez**2, 0) * valid
        f32 = lambda a: a.astype(np.float32)
        post = Posterior(f32(Ez), f32(varz), f32(gam), f32(beta), valid, lengths, elbos)
        if student and n_rounds > 1:
            post.target, post.beta_eff = X, f32(beta * lam_max)
        return post

    def _ss_stats(self, gam, m, v, valid):
        g = gam * valid
        nv = np.broadcast_to(valid, g.shape).sum(axis=(0, 2)).astype(np.float64)
        return (g.sum(axis=(0, 2)), (g * (m**2 + v)).sum(axis=(0, 2)), nv)

    def _update_slab_hyper(self, sum_g, sum_g_w2, n_pos):
        self.qa = self.a0 + 0.5 * sum_g
        self.qb = self.b0 + 0.5 * sum_g_w2
        self.qe = self.e0 + sum_g
        self.qf = self.f0 + n_pos - sum_g

    def _elbo_ss(self, gam, m, v, valid, beta, Eerr, n_obs, include_global, per_signal: bool = False):
        """ELBO of the batch; with ``per_signal`` (and no global terms) a (B,) array, one ELBO per signal."""
        Ea, Ela, Elp, El1p = self._hyper_expectations()
        cb, db = self.c0 + 0.5 * n_obs, self.d0 + 0.5 * Eerr
        Elb = digamma(cb) - np.log(db)
        g = gam.astype(np.float64)
        kl_slab = 0.5 * (Ea * (m**2 + v) - 1 - Ela - np.log(v))
        per = g * Elp + (1 - g) * El1p - xlogy(g, g) - xlogy(1 - g, 1 - g) - g * kl_slab
        each = (0.5 * n_obs * (Elb - _LOG2PI) - 0.5 * (cb / db) * Eerr + (per * valid).sum(axis=(1, 2))
                + _gamma_kl_terms(self.c0, self.d0, cb, db))
        if per_signal:
            assert not include_global
            return each
        total = each.sum()
        if include_global:
            total += _gamma_kl_terms(self.a0, self.b0, self.qa, self.qb).sum()
            total += _beta_kl_terms(self.e0, self.f0, self.qe, self.qf).sum()
        return float(total)

    def _infer_ard(self, signals, n_iter: int = 30, tol: float = 1e-4, compute_elbo: bool = False,
                   learn_hyper: bool = False) -> Posterior:
        X, lengths = _batch(signals)
        B, C, P = X.shape
        Dhat, G = self._fft_ops(P)
        dnorm = (self.D**2).sum(axis=(1, 2))[None, :, None].astype(np.float32)
        valid = self._valid(lengths, P)
        n_obs = (lengths * C).astype(np.float64)
        DtX = self._Dt(X, Dhat, P) * valid
        mu = np.zeros((B, self.K, P), np.float32)
        alpha = np.ones_like(mu)
        beta = (10.0 * n_obs / np.maximum((X**2).sum(axis=(1, 2)), 1e-12)).astype(np.float32)
        elbos: list[float] = []
        for it in range(n_iter):
            bb = beta[:, None, None]
            prec = bb * dnorm + alpha
            r = (bb * DtX - bb * self._DtD(mu, G, P) - alpha * mu) * valid
            zr = r / prec
            p = zr.copy()
            rz = (r * zr).sum(axis=(1, 2))
            mu_old = mu.copy()
            for _ in range(self.cg_steps):
                Ap = (bb * self._DtD(p, G, P) + alpha * p) * valid
                step = (rz / np.maximum((p * Ap).sum(axis=(1, 2)), 1e-30))[:, None, None]
                mu = mu + step * p
                r = r - step * Ap
                zr = r / prec
                rz_new = (r * zr).sum(axis=(1, 2))
                p = zr + (rz_new / np.maximum(rz, 1e-30))[:, None, None] * p
                rz = rz_new
            s = valid / prec
            alpha = np.where(valid, (self.a0 + 0.5) / (self.b0 + 0.5 * (mu**2 + s)), 1.0).astype(np.float32)
            resid = X - self.reconstruct(mu, Dhat)
            Eerr = (resid.astype(np.float64) ** 2).sum(axis=(1, 2)) + (s * dnorm).sum(axis=(1, 2))
            beta = ((self.c0 + 0.5 * n_obs) / (self.d0 + 0.5 * Eerr)).astype(np.float32)
            if compute_elbo:
                elbos.append(self._elbo_ard(mu, s, valid, Eerr, n_obs))
            delta = np.linalg.norm(mu - mu_old) / max(np.linalg.norm(mu), 1e-12)
            if it > 2 and delta < tol:
                break
        return Posterior(mu, s, (1.0 - alpha * s) * valid, beta, valid, lengths, elbos)

    def _elbo_ard(self, mu, s, valid, Eerr, n_obs) -> float:
        cb, db = self.c0 + 0.5 * n_obs, self.d0 + 0.5 * Eerr
        Elb = digamma(cb) - np.log(db)
        lik = 0.5 * n_obs * (Elb - _LOG2PI) - 0.5 * (cb / db) * Eerr
        vm = np.broadcast_to(valid, mu.shape)
        Ez2 = mu.astype(np.float64)[vm] ** 2 + s[vm]
        aa, ba = self.a0 + 0.5, self.b0 + 0.5 * Ez2
        Ela, Ea = digamma(aa) - np.log(ba), aa / ba
        prior_z = 0.5 * (Ela - _LOG2PI) - 0.5 * Ea * Ez2
        ent_z = 0.5 * np.log(2 * np.pi * np.e * s[vm].astype(np.float64))
        return float(lik.sum() + prior_z.sum() + ent_z.sum()
                     + _gamma_kl_terms(self.a0, self.b0, aa, ba).sum()
                     + _gamma_kl_terms(self.c0, self.d0, cb, db).sum())

    # ------------------------------------------------------------------ M-step (dictionary)
    def _accumulate(self, post: Posterior, X: np.ndarray, rho: float) -> None:
        """Add this batch's expected sufficient statistics (weighted by E[beta]) to the running ones."""
        B, C, P = X.shape
        K, L = self.K, self.L
        w = np.sqrt(post.beta if post.beta_eff is None else post.beta_eff)[:, None, None]
        Zh = self._rfft(post.mu * w)  # (F,K,B)
        Xh = np.moveaxis(sfft.rfft(X * w, axis=-1, workers=-1), (0, 2), (2, 0))  # (F,C,B)
        # R[tau]_{kk'} = sum_b beta_b sum_n mu_k[n] mu_k'[n+tau]
        R = sfft.irfft(Zh.conj() @ Zh.transpose(0, 2, 1), n=P, axis=0, workers=-1)  # (P,K,K)
        Rl = R[np.arange(-(L - 1), L) % P]
        # only the supported (k, l), l < L_k, are unknowns: A[(k,l),(k',l')] = R[l - l']_{kk'}
        ks, ls = np.nonzero(self.support)
        A = Rl[ls[:, None] - ls[None, :] + L - 1, ks[:, None], ks[None, :]]
        A[np.diag_indices(len(ks))] += (post.s * (w**2)).sum(axis=(0, 2))[ks]
        # b[(k,l), c] = sum_b beta_b sum_m mu_k[m] x_c[m + l]
        Cxz = sfft.irfft(Zh.conj() @ Xh.transpose(0, 2, 1), n=P, axis=0, workers=-1)[:L]  # (L,K,C)
        Bst = Cxz[ls, ks]
        if self._A is None:
            self._A, self._Bstat = A, Bst
        else:
            self._A = rho * self._A + A
            self._Bstat = rho * self._Bstat + Bst

    def _solve_dictionary(self) -> np.ndarray:
        scale = np.trace(self._A) / len(self._A)
        if not scale > 0:  # no active coefficients yet: keep the current dictionary
            return np.ones(self.K)
        A = self._A + self.dict_ridge * scale * np.eye(len(self._A))
        sol = cho_solve(cho_factor(A), self._Bstat)  # (sum_k L_k, C)
        D = np.zeros((self.K, self.L, self.C))
        D[np.nonzero(self.support)] = sol
        D = D.transpose(0, 2, 1)
        norms = np.sqrt((D**2).sum(axis=(1, 2), keepdims=True))
        self.D = (D / np.maximum(norms, 1e-12)).astype(np.float32)
        return norms[:, 0, 0]

    def init_dictionary(self, signals: list[np.ndarray]) -> None:
        """Initialise atoms with high-energy random patches of the data, and the slab hyperparameters."""
        self.C = signals[0].shape[0]
        atoms = []
        while len(atoms) < self.K:
            k = len(atoms)
            patch = self._seed_patch(signals[self.rng.integers(len(signals))], k)
            if patch is not None and (patch**2).sum() > 1e-6:
                atoms.append(patch)
        D = np.stack(atoms).astype(np.float32)
        self.D = D / np.sqrt((D**2).sum(axis=(1, 2), keepdims=True))
        # slab: amplitude ~ norm of a typical high-energy patch; inclusion rate ~ one atom per K L_k frames
        # float64: the patches are float32, and a float32 qb would put E[log alpha] in single precision
        amp2 = np.array([(a**2).sum() for a in atoms], dtype=np.float64)
        amp2 = np.array([np.median(amp2[self.Lk == l]) for l in self.Lk], dtype=np.float64)  # per length class
        self.qa, self.qb = np.ones(self.K), amp2
        self.qe, self.qf = np.ones(self.K), (self.K * self.Lk).astype(np.float64)

    def _seed_patch(self, x: np.ndarray, k: int, n_cand: int = 8):
        """Highest-energy of ``n_cand`` random length-L_k patches of x, zero-padded to L (None if too short)."""
        lk = int(self.Lk[k])
        if x.shape[1] < lk:
            return None
        cand = [x[:, t : t + lk] for t in self.rng.integers(0, x.shape[1] - lk + 1, n_cand)]
        out = np.zeros((x.shape[0], self.L), np.float32)
        out[:, :lk] = max(cand, key=lambda a: (a**2).sum())
        return out

    def fit(
        self,
        signals: list[np.ndarray],
        crop: int = 400,
        batch_size: int = 32,
        n_batches: int = 200,
        forget: float = 0.9,
        forget_memory: float | None = None,
        anneal_from: float = 0.1,
        anneal_frac: float = 0.5,
        verbose: bool = True,
        **infer_kw,
    ) -> "BayesianCSC":
        """Online VB-EM on random fixed-length crops: E-step -> accumulate statistics -> solve for D.

        Deterministic annealing: the spike-slab E-step uses a tempered likelihood (beta -> tau * beta)
        with tau rising geometrically from ``anneal_from`` to 1 over the first ``anneal_frac`` of the
        batches, which lets atoms settle on coarse structure before sparsity becomes strict and
        markedly reduces the local optima that plague (VB-)EM dictionary learning.

        The dictionary's sufficient statistics are averaged with forgetting factor ``forget`` (memory of
        about 1 / (1 - forget) batches). With ``forget_memory`` = M, forgetting slows once annealing ends:
        the memory grows by one batch per batch, from 1 / (1 - forget) up to M, i.e. a cumulative average
        over the post-annealing batches (Mairal et al., 2010), capped at M batches. Statistics gathered
        under the tempered likelihood are still forgotten quickly. Slab hyperparameters always use ``forget``.
        """
        if self.D is None:
            self.init_dictionary(signals)
        long_enough = [x for x in signals if x.shape[1] >= self.L]
        n_anneal = max(1, int(anneal_frac * n_batches))
        for i in range(n_batches):
            self.temperature = min(1.0, anneal_from ** (1.0 - i / n_anneal)) if anneal_from < 1 else 1.0
            batch = []
            for j in self.rng.integers(len(long_enough), size=batch_size):
                x = long_enough[j]
                t = self.rng.integers(0, max(1, x.shape[1] - crop + 1))
                batch.append(x[:, t : t + crop])
            post = self.infer(batch, **infer_kw)
            X = post.target if post.target is not None else _batch(batch, post.mu.shape[-1])[0]
            rho = forget
            if forget_memory is not None and i >= n_anneal:
                rho = 1.0 - 1.0 / max(1.0 / (1.0 - forget), min(forget_memory, 1.0 / (1.0 - forget) + i - n_anneal))
            self._accumulate(post, X, rho)
            if self.prior == "spike_slab":
                # sum_i gamma_i, sum_i gamma_i E[w_i^2] (= E[z_i^2]), number of positions
                st = np.stack([(post.pip * post.valid).sum(axis=(0, 2)), post.energy.sum(axis=(0, 2)),
                               np.broadcast_to(post.valid, post.pip.shape).sum(axis=(0, 2)).astype(float)])
                self._hyp = st if self._hyp is None else forget * self._hyp + st
                self._update_slab_hyper(*self._hyp)
            norms = self._solve_dictionary()
            dead = norms < 1e-6 * max(norms.max(), 1e-12)
            for k in np.flatnonzero(dead):  # re-seed unused atoms from the data
                a = None
                while a is None:
                    a = self._seed_patch(batch[self.rng.integers(len(batch))], k)
                self.D[k] = a / max(np.linalg.norm(a), 1e-12)
            if dead.any() and self._hyp is not None:
                # A dead atom has learned pi_k ~ 0, so a fresh patch would never be switched on and would
                # die again.  Give re-seeded atoms the usage statistics of a typical (median) atom.
                alive = ~dead
                if alive.any():
                    self._hyp[0, dead] = np.median(self._hyp[0, alive])
                    self._hyp[1, dead] = np.median(self._hyp[1, alive])
                    self._update_slab_hyper(*self._hyp)
            if verbose and (i % 10 == 0 or i == n_batches - 1):
                active = (post.pip > 0.5).sum() / max(post.valid.sum(), 1)
                snr = 10 * np.log10(np.mean([(x**2).mean() for x in batch]) * np.mean(post.beta))
                print(f"  batch {i:4d}  tau {self.temperature:.3f}  E[beta]-SNR {snr:5.1f} dB  "
                      f"active {active:.4f}  dead {int(dead.sum())}", flush=True)
        self.temperature = 1.0
        return self

    def save(self, path) -> None:
        np.savez(path, D=self.D, K=self.K, L=self.L, Lk=self.Lk, prior=self.prior,
                 hyper=np.array([self.a0, self.b0, self.c0, self.d0, self.e0, self.f0]),
                 qa=self.qa, qb=self.qb, qe=self.qe, qf=self.qf, cg_steps=self.cg_steps,
                 nu=np.nan if self.nu is None else self.nu)

    @classmethod
    def load(cls, path) -> "BayesianCSC":
        z = np.load(path, allow_pickle=False)
        a0, b0, c0, d0, e0, f0 = z["hyper"]
        Lk = z["Lk"] if "Lk" in z.files else int(z["L"])
        m = cls(int(z["K"]), Lk, str(z["prior"]), a0, b0, c0, d0, e0, f0, int(z["cg_steps"]))
        m.D, m.C = z["D"], z["D"].shape[1]
        m.qa, m.qb, m.qe, m.qf = z["qa"], z["qb"], z["qe"], z["qf"]
        if "nu" in z.files and np.isfinite(z["nu"]):
            m.nu = float(z["nu"])
        return m
