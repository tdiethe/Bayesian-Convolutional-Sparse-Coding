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


def test_slow_forgetting_m_step_recovers_atoms():
    # the growing-memory M-step only changes the weights of past statistics after annealing; it should
    # recover the true atoms about as well as the default forgetting factor (same data and seeds; recovery
    # is non-convex and varies by ~0.03 between seeds, so compare averages over 3 seeds)
    sigs, D = make_data(n=60, seed=4)
    match = {None: [], 1000: []}
    for fm in match:
        for seed in range(3):
            m = BayesianCSC(n_atoms=6, atom_len=18, seed=seed)
            m.fit(sigs, crop=300, batch_size=16, n_batches=80, forget_memory=fm, verbose=False)
            match[fm].append(atom_match(m.D, D))
    slow, default = np.array(match[1000]), np.array(match[None])
    assert slow.mean() > default.mean() - 0.02 and slow.min() > 0.75, match


# ------------------------------------------------------------------ multi-scale (mixed-length) atoms
def make_mixed_data(lens=(6, 6, 16, 16), n=60, C=8, N=300, active=6, noise=0.05, seed=1):
    rng = np.random.default_rng(seed)
    K, L = len(lens), max(lens)
    D = np.zeros((K, C, L), np.float32)
    for k, lk in enumerate(lens):
        D[k, :, :lk] = rng.standard_normal((C, lk))
    D /= np.linalg.norm(D.reshape(K, -1), axis=1)[:, None, None]
    sigs = []
    for _ in range(n):
        x = np.zeros((C, N), np.float32)
        for _ in range(active):
            k = rng.integers(K)
            t = rng.integers(N - lens[k] + 1)
            x[:, t : t + lens[k]] += rng.choice([-1, 1]) * rng.uniform(1, 3) * D[k, :, : lens[k]]
        sigs.append(x + noise * rng.standard_normal(x.shape).astype(np.float32))
    return sigs, D


def mixed_model(lens, C, prior="spike_slab", seed=0):
    rng = np.random.default_rng(seed)
    m = BayesianCSC(n_atoms=len(lens), atom_len=list(lens), prior=prior)
    m.init_dictionary([rng.standard_normal((C, 80)).astype(np.float32)])
    return m


def test_mixed_length_operators_support_and_valid_positions():
    rng = np.random.default_rng(0)
    lens = [3, 5, 8]
    m = mixed_model(lens, C=2)
    assert m.L == 8 and np.all(m.D[~np.broadcast_to(m.support[:, None, :], m.D.shape)] == 0)
    N = 20
    X, lengths = _batch([np.zeros((2, N), np.float32)])
    P = X.shape[-1]
    valid = m._valid(lengths, P)
    assert list(valid.sum(axis=(0, 2))) == [N - l + 1 for l in lens]
    mu = (rng.standard_normal((1, 3, P)) * valid).astype(np.float32)
    rec = m.reconstruct(mu)[0]
    direct = np.zeros((2, P))
    for k, lk in enumerate(lens):
        for c in range(2):
            direct[c, :N] += np.convolve(mu[0, k, : N - lk + 1], m.D[k, c, :lk])
    np.testing.assert_allclose(rec, direct, atol=1e-4)  # exact linear model, no wrap-around
    Dhat, G = m._fft_ops(P)
    x = rng.standard_normal((1, 2, P)).astype(np.float32)
    x[:, :, N:] = 0
    lhs, rhs = (rec * x[0]).sum(), (mu * m._Dt(x, Dhat, P) * valid).sum()
    assert abs(lhs - rhs) < 1e-4 * abs(lhs)  # adjoint on the valid positions
    # masked cross-Gram matches D^T D of a spike of every atom, including the exact zeros
    Om = m.atom_xcorr()
    L = m.L
    lo, hi = m._lag_bounds()
    for k in range(3):
        e = np.zeros((1, 3, P), np.float32)
        e[0, k, 10] = 1.0
        resp = m._DtD(e, G, P)[0]
        np.testing.assert_allclose(resp[:, 10 - (L - 1) : 10 + L], Om[k], atol=1e-5)
        for k2 in range(3):
            j = np.arange(2 * L - 1)
            assert np.all(Om[k, k2][(j < lo[k, k2]) | (j >= hi[k, k2])] == 0)


def test_mixed_length_inference_monotone_and_engines_agree():
    lens = (6, 6, 16, 16)
    sigs, D = make_mixed_data(lens, n=4)
    m = mixed_model(lens, C=8)
    m.D = D
    post = m.infer(sigs, compute_elbo=True, n_rounds=8, learn_hyper=True)
    e = np.array(post.elbo)
    assert np.all(np.diff(e) >= -1e-5 * np.abs(e[:-1])), np.diff(e)
    assert np.abs(np.log(post.beta / 400.0)).max() < np.log(1.15), post.beta
    assert 15 <= (post.pip > 0.5).sum() <= 40, (post.pip > 0.5).sum()
    assert not (post.pip * ~post.valid).any()  # no code outside each atom's valid range
    full = m.infer(sigs, compute_elbo=True, n_rounds=8, engine="full")
    assert abs(full.elbo[-1] - post.elbo[-1]) < 0.02 * abs(post.elbo[-1])


def test_mixed_length_dictionary_learning_recovers_atoms():
    # two 6-frame and two 16-frame true atoms, learned with three 9-frame and three 20-frame atoms.
    # Non-convex like the single-length case: over 4 seeds 11 of 16 true atoms are recovered at >= 0.97
    # and the worst at 0.61-0.84 (a 20-frame-only dictionary on the same data: 12 of 16, worst 0.58-1.0).
    lens = (6, 6, 16, 16)
    sigs, D = make_mixed_data(lens, seed=6)
    m = BayesianCSC(n_atoms=6, atom_len=[9, 9, 9, 20, 20, 20], seed=2)
    m.fit(sigs, crop=300, batch_size=16, n_batches=80, verbose=False)
    assert np.all(m.D[~np.broadcast_to(m.support[:, None, :], m.D.shape)] == 0)  # support kept by the M-step
    match = atom_match(m.D, D)
    assert (match > 0.95).sum() >= 3 and match.min() > 0.8, match


def test_training_is_reproducible_and_hyperparameters_are_float64():
    # float32 data must not leave float32 slab hyperparameters: E[log alpha] would then be computed in
    # single precision and online VB-EM amplifies the round-off into a different dictionary.
    signals, _ = make_data(n=20, seed=3)  # float32
    for lens in (10, [6, 6, 12, 12]):
        m = BayesianCSC(4, lens, seed=5)
        m.init_dictionary(signals)
        for name in ("qa", "qb", "qe", "qf"):
            assert np.asarray(getattr(m, name)).dtype == np.float64, name
        fits = [BayesianCSC(4, lens, seed=5).fit(signals, crop=120, batch_size=8, n_batches=6, verbose=False)
                for _ in range(2)]
        assert np.array_equal(fits[0].D, fits[1].D)


# ------------------------------------------------------------------ second layer (learned pooling)
def test_layer2_input_and_roundtrip(tmp_path):
    from bcsc.hierarchy import layer2_input, load_layer2, save_layer2

    E = np.zeros((3, 10), np.float32)
    E[1, 4:6] = 8.0  # atom 1 fires in bin 1 (frames 4-7) only
    X = layer2_input({"Ez2": E}, hop=4)
    assert X.shape == (3, 3)  # ceil(10 / 4) bins, zero-padded
    assert np.allclose(X[[0, 2]], 0) and X[1, 1] > 0 and X[1, 0] == 0 and X[1, 2] == 0
    assert np.isclose(X[1, 1], np.log(1e-3 + 4.0) - np.log(1e-3))  # mean energy 16 / 4 frames, minus median
    m = BayesianCSC(n_atoms=2, atom_len=3, seed=0)
    m.init_dictionary([np.random.default_rng(0).standard_normal((3, 20)).astype(np.float32)])
    save_layer2(m, 4, tmp_path / "l2.npz")
    m2, hop = load_layer2(tmp_path / "l2.npz")
    assert hop == 4 and np.array_equal(m2.D, m.D)


# ------------------------------------------------------------------ PCEN front end
def test_pcen_adaptive_gain():
    from bcsc.frontend import pcen, remove_background

    rng = np.random.default_rng(0)
    S = np.log(1e-6) + 0.1 * rng.standard_normal((4, 600))  # stationary background (log power)
    S[:, 300:303] += 6.0  # a 30 ms onset, ~400x the background power
    P = pcen(S)
    assert P[:, 300].min() > 5 * np.abs(P[:, 100:290]).max()  # the onset stands out
    loud = pcen(S + np.log(100.0))  # +20 dB level change: the adaptive gain cancels most of it
    assert np.abs(np.median(loud[:, :290]) - np.median(P[:, :290])) < 0.2 * np.median(P[:, :290]) + 1e-3
    Q = remove_background(S, "pcen")
    assert np.allclose(np.median(Q, axis=1), 0, atol=1e-6) and Q.dtype == np.float32


# ------------------------------------------------------------------ Student-t likelihood
def test_student_t_default_path_unchanged_and_roundtrip(tmp_path):
    sigs, D = make_data(n=8, seed=3)
    m = model_with(D, "spike_slab")
    p0 = m.infer(sigs)
    assert p0.target is None and p0.beta_eff is None
    m.nu = 8.0
    p1 = m.infer(sigs)
    assert p1.target is not None and np.isfinite(p1.mu).all() and (p1.beta_eff >= p1.beta).all()
    m.save(tmp_path / "t.npz")
    assert BayesianCSC.load(tmp_path / "t.npz").nu == 8.0
    m.nu = None
    m.save(tmp_path / "g.npz")
    assert BayesianCSC.load(tmp_path / "g.npz").nu is None
    assert np.array_equal(m.infer(sigs).mu, p0.mu)  # Gaussian path is deterministic and untouched


def test_student_t_robust_to_outliers():
    # true atoms plus sparse large outliers (10% of cells, +-12 noise sd): under a Gaussian likelihood the
    # outliers inflate the noise estimate, so true activations no longer pay for themselves and are lost;
    # the Student-t likelihood down-weights the outliers and keeps (nearly) the clean-data activations
    sigs, D = make_data(n=12, seed=5, noise=0.1)
    rng = np.random.default_rng(0)
    noisy = []
    for x in sigs:
        mask = rng.random(x.shape) < 0.1
        noisy.append(x + (mask * rng.choice([-1.2, 1.2], x.shape)).astype(np.float32))
    act = {}
    for nu in (None, 3.0):
        m = model_with(D, "spike_slab")
        m.nu = nu
        post = m.infer(noisy)
        act[nu] = float((post.pip > 0.5).sum())
    clean = float((model_with(D, "spike_slab").infer(sigs).pip > 0.5).sum())
    assert abs(act[3.0] - clean) < abs(act[None] - clean), (act, clean)


def test_student_t_dictionary_learning_recovers_atoms():
    # Gaussian synthetic noise: the Student-t model (nu = 8) should learn about as well as the Gaussian one
    sigs, D = make_data(n=60, seed=4)
    match = {}
    for nu in (None, 8.0):
        match[nu] = np.array([atom_match(BayesianCSC(n_atoms=6, atom_len=18, seed=s, nu=nu).fit(
            sigs, crop=300, batch_size=16, n_batches=80, verbose=False).D, D) for s in range(3)])
    assert match[8.0].mean() > match[None].mean() - 0.03 and match[8.0].min() > 0.75, match
