import copy

import numpy as np
import pytest

from bcsc.compare import SameSource
from bcsc.features import encode, pool
from bcsc.implicit import dictionary_gradient, match_loss, pooled_features
from bcsc.model import BayesianCSC, Posterior


def dense_fixed_point(model, x, beta, state=None, sweeps=3000, tol=1e-13):
    """Sequential CAVI in double precision at fixed beta, alpha, pi: the exact fixed point of a small problem."""
    K, C, L = model.D.shape
    T, Tc = x.shape[1], x.shape[1] - L + 1
    Phi = np.zeros((C, T, K, Tc))
    for t in range(Tc):
        Phi[:, t : t + L, :, t] = np.moveaxis(model.D.astype(np.float64), 0, 2)
    Phi = Phi.reshape(C * T, K * Tc)
    G, Ea = Phi.T @ Phi, np.repeat(model.qa / model.qb, Tc).astype(np.float64)
    _, Ela, Elp, El1p = (np.asarray(a, np.float64)[0, :, 0] for a in model._hyper_expectations())
    v = 1.0 / (beta * np.diag(G) + Ea)
    const = np.repeat(Elp - El1p + 0.5 * Ela, Tc) + 0.5 * np.log(v)
    g, m, E = (np.zeros(K * Tc) for _ in range(3)) if state is None else (a.copy() for a in state)
    r = Phi.T @ x.astype(np.float64).ravel() - G @ E
    for _ in range(sweeps):
        change = 0.0
        for i in range(K * Tc):
            m[i] = beta * v[i] * (r[i] + G[i, i] * E[i])
            g[i] = 1.0 / (1.0 + np.exp(-np.clip(const[i] + 0.5 * m[i] ** 2 / v[i], -700, 700)))
            d = g[i] * m[i] - E[i]
            E[i] += d
            r -= d * G[:, i]
            change = max(change, abs(d))
        if change < tol:
            break
    pad = lambda a: np.pad(a.reshape(K, Tc), ((0, 0), (0, L - 1)))[None]
    post = Posterior(pad(E), pad(g * (m**2 + v) - E**2), pad(g), np.array([beta]), pad(np.ones(K * Tc)) > 0, np.array([T]))
    return post, (g, m, E)


def small_problem():
    rng = np.random.default_rng(0)
    model = BayesianCSC(3, 5, seed=0)
    x = rng.standard_normal((6, 40)).astype(np.float32) * 0.3
    model.init_dictionary([x])
    D = rng.standard_normal((3, 6, 5))
    model.D = (D / np.sqrt((D**2).sum((1, 2), keepdims=True))).astype(np.float32)
    for k, t in ((0, 4), (0, 9), (1, 12), (2, 20), (2, 22), (1, 30)):
        x[:, t : t + 5] += 2.0 * model.D[k]
    return model, x


@pytest.mark.parametrize("seed", [0, 1])
def test_exact_gradient_matches_finite_differences(seed):
    model, x = small_problem()
    beta, rng = 4.0, np.random.default_rng(seed)
    post, state = dense_fixed_point(model, x, beta)
    assert ((post.pip > 0.01) & (post.pip < 0.99)).sum() > 5  # inclusion probabilities that can move
    gE, gP = (rng.standard_normal((1, 3, 1)) * np.ones_like(post.mu) * post.valid for _ in range(2))
    f32 = copy.copy(post)
    f32.mu, f32.s, f32.pip, f32.beta = (a.astype(np.float32) for a in (post.mu, post.s, post.pip, post.beta))
    grad = dictionary_gradient(model, [x], f32, gE, gP, exact=True, cg_steps=200, tol=1e-7)

    def loss(D):
        q = copy.copy(model)
        q.D = D / np.sqrt((D**2).sum((1, 2), keepdims=True))
        p, _ = dense_fixed_point(q, x, beta, state)
        return (gE * (p.mu**2 + p.s)).sum() + (gP * p.pip).sum()

    D = model.D.astype(np.float64)
    for _ in range(3):
        d = rng.standard_normal(D.shape)
        d /= np.linalg.norm(d)
        fd = (loss(D + 1e-5 * d) - loss(D - 1e-5 * d)) / 2e-5
        assert abs((grad * d).sum() - fd) < 2e-3 * np.linalg.norm(grad)


def test_pooled_features_match_pool_and_backward():
    model, x = small_problem()
    X = [x, x[:, ::-1].copy()]
    post = model.infer(X)
    F, back = pooled_features(post)
    np.testing.assert_allclose(F, np.stack([pool(c, floors=(0.3, 10.0)) for c in encode(model, X, verbose=False)]), atol=1e-4)
    rng = np.random.default_rng(0)
    w, dE, dP = rng.standard_normal(F.shape), *(rng.random((2,) + post.mu.shape) * post.valid)
    gE, gP = back(w)
    q, e = copy.copy(post), 1e-3
    q.s, q.pip = post.s + e * dE, post.pip + e * dP
    fd = (w * (pooled_features(q)[0] - F)).sum() / e
    assert abs((gE * dE).sum() + (gP * dP).sum() - fd) < 0.02 * abs(fd) + 1e-2


def test_match_loss_gradient():
    rng = np.random.default_rng(0)
    s = 2 * rng.standard_normal((60, 5))
    F = np.concatenate([s + rng.standard_normal(s.shape), s + rng.standard_normal(s.shape)])
    head = SameSource().fit(F, np.tile(np.arange(60), 2))
    A, B = F[:8], F[60:68]
    loss, acc, gA, gB = match_loss(A, B, head, tau=1.7)
    S = head.log_bayes_factor(A, B) / 1.7
    lse = lambda S, ax: np.log(np.exp(S).sum(axis=ax))
    assert abs(loss + 0.5 * ((np.diag(S) - lse(S, 1)).mean() + (np.diag(S) - lse(S, 0)).mean())) < 1e-9 and acc > 0.5
    dA, dB, e = rng.standard_normal(A.shape), rng.standard_normal(B.shape), 1e-5
    f = lambda t: match_loss(A + t * dA, B + t * dB, head, tau=1.7)[0]
    assert abs((gA * dA).sum() + (gB * dB).sum() - (f(e) - f(-e)) / (2 * e)) < 1e-6
