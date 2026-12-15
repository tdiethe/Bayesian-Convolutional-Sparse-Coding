import numpy as np
import pytest

from bcsc.model import BayesianCSC, _batch


def make_data(n=40, C=8, N=300, K=4, L=12, active=6, noise=0.05, seed=1):
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((K, C, L)).astype(np.float32)
    D /= np.linalg.norm(D.reshape(K, -1), axis=1)[:, None, None]
    sigs = []
    for _ in range(n):
        z = np.zeros((K, N - L + 1), np.float32)
        for _ in range(active):
            z[rng.integers(K), rng.integers(N - L + 1)] = rng.choice([-1, 1]) * rng.uniform(1, 3)
        x = np.zeros((C, N), np.float32)
        for k in range(K):
            for c in range(C):
                x[c] += np.convolve(z[k], D[k, c])
        sigs.append(x + noise * rng.standard_normal(x.shape).astype(np.float32))
    return sigs, D


def atom_match(learned, true):
    """For each true atom, best |normalised cross-correlation| over learned atoms and shifts."""
    K, C, L = true.shape
    out = []
    for k in range(K):
        out.append(max(
            np.abs(sum(np.correlate(learned[j, c], true[k, c], mode="full") for c in range(C))).max()
            for j in range(len(learned))
        ))
    return np.array(out)


def model_with(D, prior):
    m = BayesianCSC(n_atoms=D.shape[0], atom_len=D.shape[2], prior=prior)
    m.init_dictionary([np.ones((D.shape[1], 50), np.float32)])
    m.D = D
    return m


def test_operators_match_direct_convolution():
    rng = np.random.default_rng(0)
    m = model_with(rng.standard_normal((3, 2, 5)).astype(np.float32), "ard")
    N = 20
    X, lengths = _batch([np.zeros((2, N), np.float32)])
    P = X.shape[-1]
    mu = np.zeros((1, 3, P), np.float32)
    mu[0, :, : N - 5 + 1] = rng.standard_normal((3, N - 5 + 1))
    rec = m.reconstruct(mu)[0]
    direct = np.zeros((2, P))
    for k in range(3):
        for c in range(2):
            direct[c, :N] += np.convolve(mu[0, k, : N - 4], m.D[k, c])
    np.testing.assert_allclose(rec, direct, atol=1e-4)
    Dhat, G = m._fft_ops(P)
    x = rng.standard_normal((1, 2, P)).astype(np.float32)
    assert abs((rec * x[0]).sum() - (mu * m._Dt(x, Dhat, P)).sum()) < 1e-3 * abs((rec * x[0]).sum())
    np.testing.assert_allclose(m._DtD(mu, G, P), m._Dt(m.reconstruct(mu), Dhat, P), atol=1e-3)
    # local cross-Gram used by the greedy CAVI matches D^T D applied to a single spike
    Om = m.atom_xcorr()
    e = np.zeros((1, 3, P), np.float32)
    e[0, 1, 10] = 1.0
    resp = m._DtD(e, G, P)[0]  # (K, P)
    np.testing.assert_allclose(resp[:, 10 - 4 : 10 + 5], Om[1], atol=1e-4)


@pytest.mark.parametrize("prior", ["ard", "spike_slab"])
def test_elbo_monotone_noise_and_sparsity(prior):
    sigs, D = make_data(n=4)
    m = model_with(D, prior)
    kw = dict(n_iter=40, tol=0) if prior == "ard" else dict(n_rounds=8, learn_hyper=True)
    post = m.infer(sigs, compute_elbo=True, **kw)
    e = np.array(post.elbo)
    assert np.all(np.diff(e) >= -1e-5 * np.abs(e[:-1])), np.diff(e)
    # true noise precision 1/0.05^2 = 400
    assert np.all(np.abs(np.log(post.beta / 400.0)) < np.log(1.5)), post.beta
    en = np.sort(post.energy.ravel())[::-1]
    assert en[:24].sum() / en.sum() > 0.9  # energy on the 4 x 6 true activations
    if prior == "spike_slab":  # genuine sparsity: few coefficients switched on
        assert 15 <= (post.pip > 0.5).sum() <= 40, (post.pip > 0.5).sum()
        assert np.abs(np.log(post.beta / 400.0)).max() < np.log(1.15), post.beta


def test_dictionary_learning_recovers_atoms():
    # CSC dictionary learning is non-convex; with an over-complete dictionary (6 atoms for 4 true),
    # atoms longer than the true ones (shift slack) and likelihood annealing it recovers the truth well
    sigs, D = make_data(n=60, seed=4)
    m = BayesianCSC(n_atoms=6, atom_len=18, seed=0)
    m.fit(sigs, crop=300, batch_size=16, n_batches=80, verbose=False)
    match = atom_match(m.D, D)
    assert match.mean() > 0.9 and match.min() > 0.85, match
