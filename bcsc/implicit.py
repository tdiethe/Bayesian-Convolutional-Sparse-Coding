r"""Gradient of a loss on the spike-and-slab posterior with respect to the dictionary (implicit differentiation).

At a fixed point of the E-step every coefficient satisfies

    u = D^T (x - D E) + |d_k|^2 E,    m = beta v u,    gamma = sigmoid(const + m^2 / 2v),    E = gamma m,

with E = E[z].  Differentiating through this instead of through the iterations needs one linear solve per signal.
With J = dE/du and G the convolutional Gram matrix, a loss with coefficient gradient g = dloss/du has

    lambda = (I + J (G - diag))^-1 g,
    dloss/dd_k[l] = sum_t lambda_k[t] r[t + l] - E_k[t] (D * lambda)[t + l],      r = x - D * E.

G is applied by FFT and the system, symmetric positive definite after scaling by sqrt(J), is solved by conjugate
gradients.  beta, alpha and pi are held fixed, and the result is projected onto the tangent space of unit-norm atoms.

``exact=True`` uses the full J, including the change of the inclusion probabilities, and matches finite differences at a
converged fixed point (tests/test_implicit.py).  The fast greedy E-step stops earlier, where that system can be
indefinite, so the default drops the inclusion term from J ("fixed support").  ``couple=False`` skips the solve
(lambda = g): each coefficient reacts to its atom while the others stay put.
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from .model import BayesianCSC, Posterior, _batch


def _correlate(model: BayesianCSC, Z: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(K, C, L): sum over signals and t of Z_k[t] X_c[t + l]."""
    Zh = model._rfft(Z.astype(np.float32))
    Xh = np.moveaxis(sfft.rfft(X.astype(np.float32), axis=-1, workers=-1), (0, 2), (2, 0))
    C = sfft.irfft(Zh.conj() @ Xh.transpose(0, 2, 1), n=Z.shape[-1], axis=0, workers=-1)
    return C[: model.L].transpose(1, 2, 0)


def dictionary_gradient(model: BayesianCSC, signals: list[np.ndarray], post: Posterior, g_energy: np.ndarray,
                        g_pip: np.ndarray, exact: bool = False, couple: bool = True, cg_steps: int = 20,
                        tol: float = 1e-2) -> np.ndarray:
    """d loss / d D for a loss with gradients ``g_energy`` = dloss/dE[z^2] and ``g_pip`` = dloss/dgamma (B, K, P)."""
    f32 = np.float32
    P = post.mu.shape[-1]
    X, _ = _batch(signals, P)
    Dhat, G = model._fft_ops(P)
    dn = (model.D.astype(np.float64) ** 2).sum(axis=(1, 2)).astype(f32)[None, :, None]
    beta = post.beta[:, None, None].astype(f32)
    v = 1.0 / (beta * dn + (model.qa / model.qb)[None, :, None].astype(f32))
    on = (post.pip > 1e-5) & post.valid
    gam = np.where(on, post.pip, 0).astype(f32)
    m = np.where(on, post.mu / np.maximum(post.pip, 1e-9), 0).astype(f32)
    dgam = gam * (1 - gam) * m * beta  # dgamma / du
    g = g_energy * (dgam * (m * m + v) + 2 * gam * m * beta * v) + g_pip * dgam
    lam = g.astype(f32)
    if couple:
        J = gam * beta * v + (m * dgam if exact else 0)
        r = np.sqrt(J)
        dot = lambda a, b: np.einsum("bkt,bkt->b", a, b, dtype=np.float64)
        res = np.where(J > 0, g / np.maximum(r, 1e-12), 0).astype(f32)
        y, p, rs = np.zeros_like(res), res.copy(), dot(res, res)
        r0, live = rs + 1e-30, rs > 0
        for _ in range(cg_steps):
            Ap = p - (J * dn) * p + r * model._DtD(r * p, G, P)
            pAp = dot(p, Ap)
            live &= pAp > 1e-6 * dot(p, p)  # negative curvature: not a strict optimum; keep the current iterate
            a = np.where(live, rs / np.maximum(pAp, 1e-30), 0)[:, None, None].astype(f32)
            y += a * p
            res -= a * Ap
            rs_new = np.where(live, dot(res, res), rs)
            live &= rs_new > tol**2 * r0
            if not live.any():
                break
            p = res + (rs_new / np.maximum(rs, 1e-30))[:, None, None].astype(f32) * p
            rs = rs_new
        lam = r * y
    out = _correlate(model, lam, X - model.reconstruct(post.mu, Dhat)) - _correlate(
        model, post.mu, model.reconstruct(lam, Dhat))
    return out - (out * model.D).sum(axis=(1, 2), keepdims=True) * model.D


def pooled_features(post: Posterior, floors: tuple[float, float] = (0.3, 10.0)):
    """Crop features as ``bcsc.features.pool`` (equal-length signals), and the map from dloss/dfeatures to
    (``g_energy``, ``g_pip``)."""
    E, T = post.mu**2 + post.s, int(post.valid[0].any(axis=0).sum())
    K, E, pip = E.shape[1], E[:, :, :T], post.pip[:, :, :T]
    mean, peak, at = floors[0] + E.mean(axis=2), floors[1] + E.max(axis=2), E.argmax(axis=2)[:, :, None]
    F = np.concatenate([np.log(mean), 100 * pip.mean(axis=2), np.log(peak)], axis=1).astype(np.float64)

    def backward(dF: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gE, gP = np.zeros(post.mu.shape, np.float32), np.zeros(post.mu.shape, np.float32)
        gE[:, :, :T] = (dF[:, :K] / mean / T)[:, :, None]
        gP[:, :, :T] = (dF[:, K : 2 * K] * 100 / T)[:, :, None]
        np.put_along_axis(gE, at, np.take_along_axis(gE, at, 2) + (dF[:, 2 * K :] / peak)[:, :, None].astype(np.float32), 2)
        return gE * post.valid, gP * post.valid

    return F, backward


def match_loss(F1: np.ndarray, F2: np.ndarray, comparer, tau: float = 1.0):
    """Negative log posterior probability of the right partner, and its gradients.

    Rows i of F1 and F2 are two crops of source i.  If exactly one of the candidates shares the query's source, its
    posterior probability is the softmax of the log Bayes factors of ``comparer`` (a ``bcsc.compare.SameSource``);
    ``tau`` tempers it.  Averages both directions.  Returns (loss, accuracy, dloss/dF1, dloss/dF2).
    """
    x, y, n = comparer.transform(F1), comparer.transform(F2), len(F1)
    c = 1.0 / ((1.0 + comparer.lam) * (1.0 - comparer.rho**2))
    a, q = c * comparer.rho, c * comparer.rho**2
    S = comparer.log_bayes_factor(F1, F2) / tau
    Sr, Sc = S - S.max(axis=1, keepdims=True), S - S.max(axis=0, keepdims=True)
    pr, pc = np.exp(Sr), np.exp(Sc)
    pr, pc, d = pr / pr.sum(axis=1, keepdims=True), pc / pc.sum(axis=0, keepdims=True), np.arange(n)
    loss = -0.5 * (np.log(pr[d, d] + 1e-300).mean() + np.log(pc[d, d] + 1e-300).mean())
    acc = 0.5 * ((S.argmax(axis=1) == d).mean() + (S.argmax(axis=0) == d).mean())
    dS = (pr + pc - 2 * np.eye(n)) / (2 * n * tau)
    back = (comparer.V / comparer.sd[:, None]).T
    return (float(loss), float(acc), (dS @ (y * a) - dS.sum(axis=1)[:, None] * x * q) @ back,
            (dS.T @ (x * a) - dS.sum(axis=0)[:, None] * y * q) @ back)
