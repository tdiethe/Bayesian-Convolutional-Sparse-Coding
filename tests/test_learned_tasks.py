"""Presence and detection in the learned space: bookkeeping and closed-form metrics."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bcsc.compare import SameSource
from benchmarks.beans_next import evaluate, learned_detection, matching, paired, presence, shortcuts
from benchmarks.beans_next.data import source_ids
from benchmarks.beans_next.evaluate import label_macro_f1, window_starts
from benchmarks.beans_next.learned_detection import auc, curves, episode_f1, pair_scores, s_norm, same_source_threshold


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
    np.testing.assert_allclose(paired.weighted_auc(p, y, w), [roc_auc_score(y, p, sample_weight=v) for v in w])


def test_auc_within_counts_only_pairs_of_one_stratum():
    rng = np.random.default_rng(0)
    y, g, p, w = rng.integers(0, 2, 80), rng.integers(0, 3, 80), rng.random(80), rng.integers(0, 3, (2, 80)).astype(float)
    w[1, (g == 1) & (y == 1)] = 0  # a stratum without positives drops out
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for v, a in zip(w, paired.auc_within(p, y, w, g)):
        pairs = v[pos][:, None] * v[neg] * (g[pos][:, None] == g[neg])
        np.testing.assert_allclose(a, (pairs * (p[pos][:, None] > p[neg])).sum() / pairs.sum())


def test_presence_table_separates_an_archive_shortcut():
    rng, n = np.random.default_rng(0), 400
    archive = rng.integers(0, 2, n)
    y = (rng.random(n) < np.where(archive == 1, 0.8, 0.2)).astype(int)  # the archive predicts the label
    data = {"t": dict(y=y, archive=archive.astype(str), species=np.arange(n).astype(str))}
    shortcut, sound = archive + 0.01 * rng.random(n), y + 2 * rng.random(n)
    rows = list(range(n))
    table = presence.tabulate(data, {"t 400 / logmel / a": [[rows, shortcut]], "t 400 / logmel / b": [[rows, sound]]})
    at = lambda name, k: table[f"mean / logmel / {name}"][k]["value"][0]
    assert at("a", "auc") > 0.75 and abs(at("a", "auc_within_archive") - 0.5) < 0.1
    assert at("b", "auc_within_archive") > 0.75


def test_weighted_macro_f1_matches_resampled_examples():
    rng = np.random.default_rng(0)
    answers = lambda: [frozenset(np.array(list("ABC"))[rng.random(3) < q].tolist()) for q in rng.choice([0.0, 0.4], 50)]
    truths, preds, w = answers(), answers(), rng.integers(0, 3, (4, 50))
    for v, f in zip(w, paired.weighted_macro_f1(truths, preds, w)):
        rows = np.repeat(np.arange(50), v)
        np.testing.assert_allclose(f, label_macro_f1([truths[i] for i in rows], [preds[i] for i in rows]))


def test_compare_averages_runs_and_pairs_examples(tmp_path):
    rng = np.random.default_rng(0)
    for name, acc in (("a", 0.5), ("b", 0.7)):
        for seed in range(3):
            bits = "".join("01"[int(c)] for c in rng.random(200) < acc)
            (tmp_path / f"{name}{seed}.json").write_text(json.dumps({"tasks": {"t": {"m": {"n": 200, "correct": bits}}}}))
    a, b = (f"{tmp_path}/{name}*.json::m" for name in "ab")
    out = paired.compare("t", [a, b, a])
    assert out[a]["accuracy"]["vs_first"] == [0.0, 0.0, 0.0] and out[b]["accuracy"]["runs"] == 3
    d, lo, hi = out[b]["accuracy"]["vs_first"]
    np.testing.assert_allclose(d, out[b]["accuracy"]["value"][0] - out[a]["accuracy"]["value"][0])
    assert lo < d < hi and lo > 0


def detection_examples(n=60, seed=0):
    """Metadata and one result file's entry: scores that only know the recording project of a clip."""
    rng = np.random.default_rng(seed)
    names = ["2015-09-04_08-04-59_unit03.1_2.wav", "2015-09-11_06-00-00_unit07.3_4.wav", "h1.5_6.wav", "dcase_MK2.7_8.wav"]
    rows, scores = [], []
    for i in range(n):
        q, background = rng.integers(4), bool(i % 2)
        rows.append(dict(task=shortcuts.DCASE, answer="ABCD"[q] if rng.random() < 0.7 else "None",
                         audio_paths=["clip"] * (5 + background), meta=dict(has_background=background),
                         source_audio_ids=names + [names[q]] * (1 + background)))
        scores.append([float(j // 2 == q // 2 and (q < 2 or j == q)) for j in range(4)])  # A and B are from one project
    answers = ["".join(sorted(evaluate._letters(r["answer"]))) for r in rows]
    run = dict(n=n, answers=answers, scores=scores)
    return pd.DataFrame(rows), run | {shortcuts.RULE: {"predictions": paired.predictions(run, "0.5")}}


def test_project_rule_explains_scores_that_only_know_the_project(tmp_path):
    d, run = detection_examples()
    assert set(run[shortcuts.RULE]["predictions"]) == {"AB", "C", "D"}
    (tmp_path / "a.json").write_text(json.dumps({"tasks": {shortcuts.DCASE: {"m": run}}}))
    out = shortcuts.detection(d, [recipe := f"{tmp_path}/a.json::m"], n_boot=50)
    assert out["project rule"]["references"] == 240 and out["project rule"]["right"] == out["project rule"]["right_from_project"]
    assert out[recipe]["vs_rule"] == [0.0, 0.0, 0.0] and out[recipe]["agreement"] == 1.0
    assert out[recipe]["passing"] == {
        shortcuts.RULE: dict(right=1.0, right_from_project=1.0, wrong_from_project=1.0, other_projects=0.0)}
    assert out[recipe]["auc_within_project"] == out[recipe]["wins_within_query"] == [0.5, 0.5, 0.5]


def matching_examples():
    """Two unseen-species queries: the right reference shares the session of the first one only, and is never the nearest in the second."""
    names = [["XC500-a.wav", "XC900000-b.wav", "inat_505.wav", "XC300000-c.wav", "XC510-q.wav"],
             ["XC800000-a.wav", "XC20-b.wav", "XC700000-c.wav", "inat_7.wav", "XC7-q.wav"]]
    return pd.DataFrame(dict(answer=["A", "C"], source_file_paths=names))


def test_matching_is_split_by_the_session_of_the_right_reference(tmp_path):
    for name, bits in (("a", "10"), ("b", "11")):
        (tmp_path / f"{name}.json").write_text(json.dumps({"tasks": {"unseen-species-4way": {"m": {"n": 2, "correct": bits}}}}))
    a, b = (f"{tmp_path}/{name}.json::m" for name in "ab")
    out = shortcuts.matching(matching_examples(), "unseen-species-4way", [a, b], n_boot=50)
    assert out["rule"]["accuracy"] == 0.5  # the nearest archive number is right in the first query, wrong in the second
    assert out["rule"]["same session"]["right"] == 0.5 and out["rule"]["archive numbers within 100"]["right"] == 0.5
    np.testing.assert_allclose(out["rule"]["same session"]["wrong"], 1 / 6)  # XC20 and XC7
    groups = ("all", "right one: same session", "right one: not same session", "only wrong ones: same session")
    assert [out[a][g]["value"][0] for g in groups] == [0.5, 1.0, 0.0, 0.0] and "none: same session" not in out[a]
    assert out[b]["only wrong ones: same session"] == dict(n=1, value=[1.0, 1.0, 1.0], vs_first=[1.0, 1.0, 1.0])


def test_crow_recordings_are_grouped_by_bird_and_year():
    name = "calltype_12__00062931__2018_{}_normed.wav".format
    d = pd.DataFrame(dict(answer=["B"], source_file_paths=[[name(x) for x in ("BC_Rosa", "N1_Azul", "BC_Azul", "N1_Rosa", "N1_Azul")]]))
    shared, closeness = shortcuts.conditions(d, "crow-4way")
    np.testing.assert_array_equal(shared["same bird and year"], [[False, True, False, False]])
    np.testing.assert_array_equal(closeness, [[0, 1, 0, 0]])


def test_a_recording_is_recognised_by_its_id_or_its_file_name():
    example = lambda sid, f: pd.DataFrame([dict(source_datasets=["inaturalist"], source_audio_ids=[sid], source_file_paths=[f])])
    with_id, without, other = (source_ids(example(*x)) for x in (("sound:3", "inat_7.wav"), (None, "inat_7.mp3"), ("sound:4", None)))
    assert with_id & without == {"inaturalist:inat_7"}
    assert other == {"inaturalist:sound:4"} and not other & with_id


def test_wins_compare_references_of_one_query_and_project():
    f = dict(example=np.array([0, 0, 0, 0, 1, 1]), same=np.array([1, 1, 1, 0, 1, 1], bool),
             right=np.array([1, 0, 0, 0, 0, 0], bool))
    s = np.array([0.5, 0.4, 0.6, 0.1, 0.9, 0.2])  # beats one of two; other projects and queries without an answer do not count
    np.testing.assert_array_equal(shortcuts.wins(s, f, 3), [[1, 0, 0], [2, 0, 0]])


def test_detection_curves_match_pairwise_counts():
    rng = np.random.default_rng(0)
    species, pool = np.repeat(np.arange(12), 3), np.repeat([0, 1], 18)
    X = rng.standard_normal((12, 4))[species] + rng.standard_normal((36, 4))
    S = X @ X.T
    queries, thr, tpr, fpr = curves(S, species, pool)
    np.testing.assert_array_equal(queries, np.arange(36))
    same = (species[:, None] == species) & ~np.eye(36, dtype=bool)
    other = (pool[:, None] == pool) & (species[:, None] != species)
    for k in (0, len(thr) // 2, len(thr) - 1):
        np.testing.assert_allclose(tpr[5, k], (S[5][same[5]] > thr[k]).mean())
        np.testing.assert_allclose(fpr[5, k], (S[5][other[5]] > thr[k]).mean())
    pos, neg = S[same], S[other]
    np.testing.assert_allclose(auc(tpr.mean(axis=0), fpr.mean(axis=0)), (pos[:, None] > neg[None]).mean(), atol=2e-3)
    partners = np.ones((36, 36), bool)
    partners[3], partners[7, same[7]] = False, [True, False]  # recording 3 has no match left, 7 only one
    queries, thr, tpr, _ = curves(S, species, pool, partners)
    np.testing.assert_array_equal(queries, np.delete(np.arange(36), 3))
    np.testing.assert_array_equal(tpr[6], S[7, np.flatnonzero(same[7])[0]] > thr)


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


def test_same_source_threshold_is_where_the_posterior_is_one_half():
    rng, g = np.random.default_rng(0), np.repeat(np.arange(400), 2)
    S = (g[:, None] == g) + 0.5 * rng.standard_normal((800, 800))  # log likelihood ratio 4 x - 2
    for prior in (0.5, 0.2):
        np.testing.assert_allclose(same_source_threshold(S, g, prior), 0.5 + np.log((1 - prior) / prior) / 4, atol=0.05)


def test_cosine_scores_are_clip_embedding_products():
    raw = raw_clips()
    m = SameSource().fit(raw["crops"], raw["clip"])
    S = pair_scores(m, raw["whole"], raw["whole"][:4], "cosine")
    E = m.embed(raw["whole"])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.testing.assert_allclose(S, E @ E[:4].T)


def test_detection_dev_table_covers_every_score():
    rng, species, pool = np.random.default_rng(0), np.repeat(np.arange(12), 3), np.repeat([0, 1], 18)
    d, group = matching.N_STATS + matching.N_CORR, np.repeat(np.arange(30), 2)
    clip, cohort = rng.standard_normal((12, d))[species], rng.standard_normal((30, d))[group]
    f = dict(plain=clip + rng.standard_normal(clip.shape), clip=clip + rng.standard_normal(clip.shape),
             cohort=cohort + rng.standard_normal(cohort.shape), group=group)
    comparer = SameSource().fit(f["cohort"], group)
    cells = {c: {name: learned_detection.dev_metrics(S, species, pool, k, thr, ~np.eye(len(S), dtype=bool))
                 for name, S, thr in learned_detection.dev_scores(f, comparer, 1 / (k + 1))} for c, k in (("2 s", 4), ("4 s", 3))}
    table = learned_detection.tabulate(cells)
    assert len(table) == 3 * 5  # two lengths and their mean; plain cosine, and two scores with and without s-norm
    best = "logmel+corr / same-source cosine, fitted on 3 s"
    row = table[f"mean / {best}"]["best_f1"]
    np.testing.assert_allclose(row["value"][0], np.mean([cells[c][best]["best_f1"][0] for c in cells]))
    np.testing.assert_allclose(row["vs_current"][0], row["value"][0] - table["mean / logmel / cosine"]["best_f1"]["value"][0])
    assert "vs_simplest" not in row and "vs_simplest" in table[f"mean / {best}, s-norm"]["best_f1"]
    assert all(m["null_f1"]["value"][0] <= m["best_f1"]["value"][0] + 1e-12 for m in table.values())
    assert all(m["best_f1_other_session"] == m["best_f1"] for m in table.values())  # here every match is from another one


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


def test_same_source_option_covers_detection_and_presence(monkeypatch):
    """evaluate.py on synthetic clips: a kind of sound is a spectral profile, and clips of one kind should match."""
    rng, profile, clips = np.random.default_rng(0), 2 * np.random.default_rng(1).standard_normal((4, 64, 1)), {}

    def clip(kind):
        clips[name := f"{kind}-{len(clips)}"] = (profile[kind] * (rng.random(250) < 0.5) + rng.standard_normal((64, 250))).astype(np.float32)
        return name

    monkeypatch.setattr(evaluate, "load_logmel", lambda p, *a: clips[p])
    monkeypatch.setattr(matching, "load_logmel", lambda p, *a: clips[p])
    F, g = matching.crop_features([clips[clip(k)] for k in np.repeat(np.arange(4), 10)], None, 1)
    embedder = matching.ClipEmbedder(SameSource().fit(F, np.repeat(np.arange(4), 10)[g]), None)
    rows = []
    for i in range(40):  # references of kinds 0-2, with a background clip in every other prompt; kind 3 is never a reference
        refs, query = rng.permutation(3), int(rng.integers(4))
        rows.append(dict(audio_paths=[clip(k) for k in refs] + [clip(3)] * (i % 2) + [clip(query)], meta={"has_background": bool(i % 2)},
                         answer="None" if query == 3 else evaluate.LETTERS[list(refs).index(query)]))
    fz = evaluate.Featurizer("logmel", None, None)
    r = evaluate.eval_detection(pd.DataFrame(rows), fz, embedder=embedder, source="logmel+corr")
    assert r["matcher"] == "same-source" and r["answers"] == [x["answer"].replace("None", "") for x in rows]
    assert r["reference_null"]["macro_f1"] > 0.8 and r["cv_threshold_macro"]["macro_f1"] > 0.9
    assert [len(s) for s in r["scores"]] == [3] * 40 and "matcher" not in evaluate.eval_detection(pd.DataFrame(rows), fz)
    w = np.ones((1, 40))
    np.testing.assert_allclose(paired.scores(r, w, "reference_null")["macro_f1"], r["reference_null"]["macro_f1"])

    kinds = rng.integers(0, 4, 60)
    p = evaluate.eval_presence(pd.DataFrame(dict(audio_paths=[[clip(k)] for k in kinds], answer=np.where(kinds < 2, "Yes", "No"))),
                               fz, embedder=embedder, source="logmel+corr")
    assert p["matcher"] == "same-source" and p["accuracy"] > 0.9
    s = paired.scores(p, np.ones((1, 60)))
    np.testing.assert_allclose([s["accuracy"][0], s["auc"][0]], [p["accuracy"], p["auc"]])
