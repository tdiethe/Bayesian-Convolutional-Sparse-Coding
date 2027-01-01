import json

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from bcsc.compare import SameSource, Whitening, scatter
from bcsc.features import band_correlations
from bcsc.model import BayesianCSC
from benchmarks.beans_next.devset import bootstrap, expected_nway, other_session, shared_rows
from benchmarks.beans_next.devset_table import SHARED, matched_difference, seed_average
from benchmarks.beans_next.matching import columns, crop_features, cut, loudest_crops, select


def make_sources(n_src=400, n_crop=4, d=6, seed=0, rank=2):
    """Features f = mean + s + e with known between-source covariance B (of the given rank) and within-source W."""
    rng = np.random.default_rng(seed)
    A, C = rng.standard_normal((d, rank)), rng.standard_normal((d, d))
    B, W = 4 * A @ A.T, 0.5 * C @ C.T + 0.1 * np.eye(d)
    s = rng.multivariate_normal(np.zeros(d), B, n_src)
    F = 3.0 + np.repeat(s, n_crop, axis=0) + rng.multivariate_normal(np.zeros(d), W, n_src * n_crop)
    return F, np.repeat(np.arange(n_src), n_crop), W, B


def test_scatter_is_unbiased_with_unequal_groups():
    F, g, W, B = make_sources(n_src=6000)
    keep = np.random.default_rng(1).random(len(F)) < 0.6
    West, Best = scatter(F[keep], g[keep])
    np.testing.assert_allclose(West, W, atol=0.05 * np.abs(W).max())
    np.testing.assert_allclose(Best, B, atol=0.08 * np.abs(B).max())


def test_log_bayes_factor_matches_joint_gaussian_densities():
    F, g, _, _ = make_sources(rank=12)
    m = SameSource(shrink=0.2).fit(F, g)
    d = F.shape[1]
    W, B = 0.8 * m.W + 0.2 * np.eye(d) * np.trace(m.W) / d, m.B
    assert np.linalg.eigvalsh(B).min() > 0  # otherwise the model clips negative between-source variances
    T, Z = B + W, np.zeros((d, d))
    X = (F[:6] - m.mean) / m.sd
    S = m.log_bayes_factor(F[:6], F[:6])
    same = multivariate_normal(np.zeros(2 * d), np.block([[T, B], [B, T]]))
    diff = multivariate_normal(np.zeros(2 * d), np.block([[T, Z], [Z, T]]))
    for i in range(6):
        for j in range(6):
            xy = np.concatenate([X[i], X[j]])
            assert abs(S[i, j] - (same.logpdf(xy) - diff.logpdf(xy))) < 1e-6


def test_same_source_beats_cosine_and_shuffled_groups():
    F, g, _, _ = make_sources(n_src=300, n_crop=4, d=12, seed=3)
    test, tg = F[800:], g[800:]
    pool = np.zeros(len(test), int)
    acc = lambda S: np.nanmean(expected_nway(S, tg, pool))
    Z = (test - test.mean(0)) / test.std(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    m = SameSource().fit(F[:800], g[:800])
    E = m.clip_embeddings(test, np.arange(len(test)))
    assert acc(m.log_bayes_factor(test, test)) > acc(Z @ Z.T) + 0.05
    assert acc(E @ E.T) > acc(Z @ Z.T) + 0.05
    shuffled = SameSource().fit(F[:800], np.random.default_rng(0).permutation(g[:800]))
    assert shuffled.rho.max() < 0.5 * m.rho.max()  # no shared source, no same-source correlation


def test_select_save_and_load(tmp_path):
    F, g, _, _ = make_sources()
    m = SameSource().fit(F, g)
    c = np.array([1, 3, 4])
    np.testing.assert_allclose(m.select(c).log_bayes_factor(F[:5, c], F[:5, c]),
                               SameSource().fit(F[:, c], g).log_bayes_factor(F[:5, c], F[:5, c]), rtol=1e-8)
    m.save(tmp_path / "m.npz")
    np.testing.assert_allclose(SameSource.load(tmp_path / "m.npz").log_bayes_factor(F[:5], F[:5]),
                               m.log_bayes_factor(F[:5], F[:5]), rtol=1e-3, atol=1e-3)


def test_embedding_weights_unit_variance_directions_by_their_correlation():
    F, g, _, _ = make_sources(n_src=4000, rank=6)
    m = SameSource(shrink=0).fit(F, g)
    E = m.embed(F) - m.embed(F).mean(axis=0)
    np.testing.assert_allclose((E**2).mean(axis=0), m.rho, rtol=0.05)
    first, second = E[::4], E[1::4]  # two crops of every source: covariance rho * rho
    np.testing.assert_allclose((first * second).mean(axis=0), m.rho**2, atol=0.05)


def test_clip_embedding_averages_crops():
    F, g, _, _ = make_sources(n_src=20)
    m = SameSource().fit(F, g)
    E = m.clip_embeddings(F, g)
    e = m.embed(F[g == 7]).mean(axis=0)
    np.testing.assert_allclose(E[7], e / np.linalg.norm(e))


def test_whitening_decorrelates_and_ignores_the_groups():
    F, g, _, _ = make_sources()
    np.testing.assert_allclose(np.cov(Whitening.fit(F, shrink=0).embed(F).T), np.eye(F.shape[1]), atol=1e-6)
    gram = lambda w: w.embed(F[:9]) @ w.embed(F[:9]).T
    reference = gram(Whitening.fit(F))
    for groups in (g, np.random.default_rng(0).permutation(g)):
        np.testing.assert_allclose(gram(SameSource().fit(F, groups).whitening()), reference, atol=0.03 * np.abs(reference).max())


def test_expected_nway_matches_sampled_trials():
    rng = np.random.default_rng(0)
    species = np.repeat(np.arange(8), 3)
    X = rng.standard_normal((8, 5))[species] + 1.5 * rng.standard_normal((24, 5))
    S, pool = X @ X.T, np.repeat([0, 1], 12)
    exact, q = expected_nway(S, species, pool), 4
    pos = [i for i in range(24) if species[i] == species[q] and i != q]
    neg = [i for i in range(24) if pool[i] == pool[q] and species[i] != species[q]]
    wins = [S[q, rng.choice(pos)] > S[q, rng.choice(neg, 3, replace=False)].max() for _ in range(20000)]
    assert abs(exact[q] - np.mean(wins)) < 0.015
    assert np.isnan(expected_nway(S, np.arange(24), pool)).all()  # no same-species recording


def test_partners_from_other_sessions():
    far = other_session(np.array(["xeno-canto:XC10", "xeno-canto:XC12", "xeno-canto:XC90000", "iNaturalist:11"]))
    np.testing.assert_array_equal(far, np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], bool))
    S = np.random.default_rng(0).standard_normal((8, 8))
    species, pool = np.array([0, 0, 0, 1, 1, 2, 3, 4]), np.zeros(8, int)
    partners = np.ones((8, 8), bool)
    partners[0, 1] = partners[3, 4] = False
    a, b = expected_nway(S, species, pool), expected_nway(S, species, pool, partners=partners)
    wins = [(S[0, 3:] < S[0, p]).sum() for p in (1, 2)]  # of 5 confusers
    choose3 = np.array([0, 0, 0, 1, 4, 10]) / 10
    assert np.isclose(a[0], choose3[wins].mean()) and np.isclose(b[0], choose3[wins[1]])
    assert np.isnan(b[3]) and not np.isnan(a[3])


def test_loudest_crops_are_ranked_and_do_not_overlap():
    S = np.full((4, 1000), -1.0)
    S[:, 420:440], S[:, 800:810] = 2.0, 1.0  # too far apart for one crop
    a, b = loudest_crops(S, 5, win=300, step=1)  # no room for a third
    assert a.shape == b.shape == (4, 300)
    assert (a == 2).sum() == 80 and (b == 1).sum() == 40 and not (b == 2).any()
    assert len(loudest_crops(S, 2, win=300)) == 2 and loudest_crops(S, 3, win=2000)[0] is S


def test_paired_bootstrap_interval():
    rng = np.random.default_rng(0)
    species, a = np.repeat(np.arange(60), 3), rng.random(180)
    m, lo, hi = bootstrap(a + 0.1, species, a)
    assert abs(m - 0.1) < 1e-9 and hi - lo < 1e-9
    m, lo, hi = bootstrap(a, species)
    assert lo < m < hi and abs(m - a.mean()) < 1e-9


def test_band_correlations_match_direct_correlations():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((64, 300)).astype(np.float32)
    S[4:8, 20:] = S[:4, :-20]  # band 1 repeats band 0 after 20 frames
    f = band_correlations(S, bands=16, lags=(0, 20), floor=1e-9)
    Z = S.reshape(16, 4, 300).mean(axis=1)
    C = np.corrcoef(Z)
    np.testing.assert_allclose(f[:136], C[np.triu_indices(16)], atol=1e-4)
    assert np.unravel_index(np.argmax(f[136:]), (16, 16)) == (1, 0) and f[136:].max() > 0.85
    assert np.isfinite(band_correlations(np.zeros((64, 10), np.float32))).all()  # silent and shorter than the lags


def test_crop_features_layout_and_model_selection():
    rng = np.random.default_rng(0)
    specs = [np.maximum(rng.standard_normal((64, n)).cumsum(axis=1) * 0.3, -3).astype(np.float32) for n in (150, 700, 1300)]
    assert [len(cut(S, 4)) for S in specs] == [1, 2, 4] and cut(specs[2], 4)[-1].shape == (64, 300)
    model = BayesianCSC(4, 16, seed=0)
    model.init_dictionary(specs)
    F0, F1, clip = crop_features(specs, model, 4, floors=((1e-3, 1e-3), (0.3, 10.0)))
    lm, _ = crop_features(specs, None, 4)
    assert clip.tolist() == [0, 1, 1, 2, 2, 2, 2] and F0.shape == F1.shape == (7, 12 + 192 + 648)
    np.testing.assert_array_equal(F1[:, 12:], lm)
    np.testing.assert_array_equal(F0[:, columns("both", F0.shape[1])], F0[:, :204])
    np.testing.assert_array_equal(F0[:, columns("logmel+corr", F0.shape[1])], lm)
    with_code, without = SameSource().fit(F1, clip), SameSource().fit(lm, clip)
    a, b = select(with_code, "logmel+corr", lm), without  # either fit compares log-mel features identically
    np.testing.assert_allclose(a.log_bayes_factor(lm, lm), b.log_bayes_factor(lm, lm), rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        select(without, "both", F1)


def test_dev_table_averages_seeds_and_can_leave_recordings_out(tmp_path):
    files = [tmp_path / "0.json", tmp_path / "1.json"]
    files[0].write_text(json.dumps({"per_query": {"row": [0.2, 0.4, None], "only one seed": [1, 1, 1]}}))
    files[1].write_text(json.dumps({"per_query": {"row": [0.4, 0.8, None]}}))
    mean = seed_average([str(f) for f in files])
    assert set(mean) == {"row"}
    np.testing.assert_allclose(mean["row"], [0.3, 0.6, np.nan])
    np.testing.assert_allclose(seed_average([str(f) for f in files], skip=[1])["row"], [0.3, np.nan, np.nan])
    groups = [{"row": np.array(v)} for v in ([0.1, 0.2], [0.2, 0.2], [0.4, 0.0], [0.7, 0.2])]
    np.testing.assert_allclose(matched_difference(groups, "row", [(2, 1), (4, 3)]), [0.2, 0.1])


def test_shared_rows_go_by_recording():
    sources = {"a": {"x:1"}, "b": {"x:2", "x:file_2"}, "c": {"x:file_2"}, "d": {"y:1"}}
    assert shared_rows(np.array(["a", "b"]), {"one": ["c", "d"], "two": ["d"]}, sources) == {"one": [1], "two": []}
    stored = {k: set(v) for k, v in json.loads(SHARED.read_text()).items()}
    assert all(v <= stored["pretrain_clips_40h"] for v in stored.values())  # devset_table.py --without relies on it
