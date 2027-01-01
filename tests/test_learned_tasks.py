"""Presence and detection in the learned space: bookkeeping and closed-form metrics."""

import numpy as np
from sklearn.metrics import roc_auc_score

from bcsc.compare import SameSource
from benchmarks.beans_next import matching, presence
from benchmarks.beans_next.evaluate import window_starts
from benchmarks.beans_next.learned_detection import auc, curves, episode_f1, pair_scores, s_norm


def raw_clips(n=30, seed=0):
    """Random features in the layout of matching.crop_features, without a dictionary."""
    rng, d = np.random.default_rng(seed), matching.N_STATS + matching.N_CORR
    clip = np.repeat(np.arange(n), rng.integers(1, 5, n))
    return dict(whole=rng.standard_normal((n, d)), crops=rng.standard_normal((len(clip), d)), clip=clip)


def test_subsets_are_balanced_and_disjoint_within_a_partition():
    y = np.random.default_rng(0).permutation(np.r_[np.ones(90, int), np.zeros(70, int)])
    parts = presence.subsets(y, 40, partitions=2)
    assert len(parts) == 6  # 70 // 20 subsets in each of two partitions
    for three in (parts[:3], parts[3:]):
        assert len(np.unique(np.concatenate(three))) == 120
    assert all(len(p) == 40 and y[p].sum() == 20 for p in parts)


def test_take_repeats_and_renumbers_clips():
    raw, rows = raw_clips(), np.array([4, 2, 4])
    t = presence.take(raw, rows)
    np.testing.assert_array_equal(t["whole"], raw["whole"][rows])
    for i, r in enumerate(rows):
        np.testing.assert_array_equal(t["crops"][t["clip"] == i], raw["crops"][raw["clip"] == r])


def test_probe_inputs_have_the_same_total_variance_per_dimension():
    raw = raw_clips()
    comparer = SameSource().fit(raw["crops"], raw["clip"])
    for recipe in presence.RECIPES:
        X = presence.probe_input(recipe, "logmel", raw, presence.learned_space(recipe, "logmel", comparer, raw))
        assert X.shape == (30, 192 if recipe == "clip" else 840)
        np.testing.assert_allclose(X.var(axis=0).sum(), X.shape[1], rtol=1e-3)
    blocks = presence.probe_input("clip+corr", "logmel", raw).var(axis=0)  # equal weight per block, whatever its size
    np.testing.assert_allclose(blocks[:192].sum(), blocks[192:].sum(), rtol=1e-3)


def test_weighted_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y, w = rng.integers(0, 2, 200), rng.integers(0, 4, (3, 200)).astype(float)
    p = np.round(rng.random(200) + 0.3 * y, 1)  # with ties
    np.testing.assert_allclose(presence.weighted_auc(p, y, w), [roc_auc_score(y, p, sample_weight=v) for v in w])


def test_detection_curves_match_pairwise_counts():
    rng = np.random.default_rng(0)
    species, pool = np.repeat(np.arange(12), 3), np.repeat([0, 1], 18)
    X = rng.standard_normal((12, 4))[species] + rng.standard_normal((36, 4))
    S = X @ X.T
    thr, tpr, fpr = curves(S, species, pool)
    same = (species[:, None] == species) & ~np.eye(36, dtype=bool)
    other = (pool[:, None] == pool) & (species[:, None] != species)
    for k in (0, len(thr) // 2, len(thr) - 1):
        np.testing.assert_allclose(tpr[5, k], (S[5][same[5]] > thr[k]).mean())
        np.testing.assert_allclose(fpr[5, k], (S[5][other[5]] > thr[k]).mean())
    pos, neg = S[same], S[other]
    np.testing.assert_allclose(auc(tpr.mean(axis=0), fpr.mean(axis=0)), (pos[:, None] > neg[None]).mean(), atol=2e-3)


def test_episode_f1_matches_simulated_episodes():
    rng, k, n = np.random.default_rng(0), 4, 200000
    hit = rng.random(n) < 0.5
    right = hit & (rng.random(n) < 0.6)  # true-positive rate 0.6, false-positive rate 0.1
    wrong = rng.binomial(k - hit, 0.1)
    simulated = 2 * right.sum() / (right.sum() + wrong.sum() + hit.sum())
    np.testing.assert_allclose(episode_f1(np.array(0.6), np.array(0.1), k), simulated, rtol=0.02)


def test_s_norm_standardises_by_both_clips():
    rng = np.random.default_rng(0)
    X, Y, C = rng.standard_normal((5, 3)), rng.standard_normal((6, 3)), rng.standard_normal((400, 3))
    S, A, B = X @ Y.T, X @ C.T, Y @ C.T
    Z = s_norm(S, A, B)
    np.testing.assert_allclose(Z[2, 4], ((S[2, 4] - A[2].mean()) / A[2].std() + (S[2, 4] - B[4].mean()) / B[4].std()) / 2)
    np.testing.assert_allclose(s_norm(3 + 2 * S, 3 + 2 * A, 3 + 2 * B), Z)  # free of the scale of the scores


def test_cosine_scores_are_clip_embedding_products():
    raw = raw_clips()
    m = SameSource().fit(raw["crops"], raw["clip"])
    S = pair_scores(m, raw["whole"], raw["whole"][:4], "cosine")
    E = m.embed(raw["whole"])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.testing.assert_allclose(S, E @ E[:4].T)


def test_embedder_accepts_windows(monkeypatch):
    rng = np.random.default_rng(0)
    S = rng.standard_normal((64, 500)).astype(np.float32)
    monkeypatch.setattr(matching, "load_logmel", lambda p, root=None: S)
    F, g = matching.crop_features([rng.standard_normal((64, 700)).astype(np.float32) for _ in range(12)], None, 2)
    e = matching.ClipEmbedder(SameSource().fit(F, g), None)
    assert list(window_starts(500, 200)) == [0, 100, 200, 300] and list(window_starts(150, 200)) == [0]
    w = e.embed([("x", t, 200) for t in window_starts(500, 200)], "logmel+corr")
    f = matching.crop_features([S[:, 100:300]], None, 1)[0]
    np.testing.assert_allclose(w[1], e.comparer.clip_embeddings(f, np.zeros(1, int))[0], atol=1e-9)
