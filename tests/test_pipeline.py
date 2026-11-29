import numpy as np
import pandas as pd
import pytest

from pitchscout import baseline, data, features, fusion, pose, unsupervised, viz
from pitchscout.report import build
from pitchscout.demo import TYPES, fake_statcast, fake_track


@pytest.fixture(scope="module")
def df():
    return data.clean(fake_statcast())


def test_prev_pitch_stays_within_at_bat(df):
    X = features.situation_features(df)
    first = df["pitch_number"] == 1
    assert (X.loc[first, "prev_pitch"] == "none").all()
    second = df.index[df["pitch_number"] == 2]
    assert (X.loc[second, "prev_pitch"].astype(str).to_numpy() == df.loc[second - 1, "pitch_type"].to_numpy()).all()


def test_time_split_holds_out_latest_games(df):
    tr, te = features.time_split(df)
    assert df.loc[tr, "game_date"].max() <= df.loc[te, "game_date"].min()
    assert not set(df.loc[tr, "game_pk"]) & set(df.loc[te, "game_pk"])


def test_baseline_beats_naive_on_planted_signal(df):
    res = baseline.fit_baseline(df)
    m = res.metrics
    assert m["stats_model"]["log_loss"] < m["naive_mix"]["log_loss"]
    assert res.oof_proba.shape == (len(df), len(res.classes))
    assert np.allclose(res.oof_proba.sum(axis=1), 1, atol=1e-6)


def test_tendencies_rows_sum_to_one(df):
    t = baseline.tendencies(df)
    filled = t["by_count"][t["n_by_count"] > 0]
    assert np.allclose(filled.sum(axis=1), 1)


def test_normalize_mirrors_lefties():
    r = pose.normalize(fake_track("FF", throws="R").frames, "R")
    l_tr = fake_track("FF", throws="R")
    l_tr.frames[..., 0] = 1 - l_tr.frames[..., 0]   # mirror image of a righty
    swap = list(range(33))
    for a, b in [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28)]:
        swap[a], swap[b] = b, a
    l_tr.frames = l_tr.frames[:, swap]
    l = pose.normalize(l_tr.frames, "L")
    assert np.allclose(r, l, atol=0.05)


def test_release_found_near_true_release():
    tr = fake_track("FF")
    assert abs(pose.find_release(tr.frames, tr.fps, "R") - tr.release) <= 3


def test_first_shot_end_detects_cut():
    a = [np.full((60, 80, 3), (0, 120, 0), np.uint8)] * 10
    b = [np.full((60, 80, 3), (200, 30, 30), np.uint8)] * 5
    assert pose.first_shot_end(a + b) == 10


def test_pose_features_exclude_post_cutoff_frames():
    tr = fake_track("FF")
    f1 = fusion.pose_features(tr, "R")
    tr.frames[tr.end:, :, :2] += 0.5          # change only frames after the cutoff
    f2 = fusion.pose_features(tr, "R")
    keys = [k for k in f1 if not k.startswith("tempo")]
    assert all(np.isclose(f1[k], f2[k]) for k in keys)


@pytest.fixture(scope="module")
def clip_models(df):
    base = baseline.fit_baseline(df)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), 240, replace=False)
    y = df.loc[idx, "pitch_type"].to_numpy()
    feats = pd.DataFrame([fusion.pose_features(fake_track(t, seed=i), "R") for i, t in zip(idx, y)], index=idx)
    games = df.loc[idx, "game_pk"].to_numpy()
    fus = fusion.fit_fusion(feats, base.oof_proba[idx], y, games, base.classes)
    uns = unsupervised.fit_unsupervised(feats, y, games, base.classes, prior=base.oof_proba[idx])
    return base, fus, uns


def test_fusion_uses_planted_tell(clip_models):
    _, fus, _ = clip_models
    assert fus.contrib.shape[0] == len(fus.y)
    imp = fusion.part_importance(fus)
    # The planted changeup tell is glove-hand height.
    top_body = [p for p in imp.index if p not in ("Stats prior",)][:3]
    assert "Glove hand" in top_body or "Hand separation" in top_body
    assert fus.metrics["stats_plus_vision"]["log_loss"] < fus.metrics["stats_only"]["log_loss"]


def test_unsupervised_outputs(clip_models):
    _, fus, uns = clip_models
    assert uns.k >= 2
    assert np.allclose(uns.proba.sum(axis=1), 1)
    assert 0 <= uns.alignment["purity"] <= 1
    assert set(uns.metrics) == {"clusters_only", "stats_plus_clusters"}
    assert uns.embedding.shape == (len(fus.y), 2)


def test_overlay_draws(tmp_path):
    import cv2
    tr = fake_track("CH")
    clip = tmp_path / "c.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(len(tr.frames)):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    w = viz.joint_weights({"Glove hand": np.ones(fusion.N_BINS)}, "R")
    viz.render_overlay(clip, tr, w, "R", tmp_path / "o.mp4", tmp_path / "o.png")
    assert (tmp_path / "o.png").exists()


def test_report_builds(tmp_path, df, clip_models):
    base, fus, uns = clip_models
    out = build(tmp_path / "r.html", "Test Pitcher", "R", "2024-04-01", "2024-09-01", df,
                baseline.tendencies(df), base, fus, uns, synthetic=True)
    html = out.read_text()
    assert "Test Pitcher" in html and "__DATA__" not in html


def test_glove_tell_detects_planted_glove_signal(df, clip_models, tmp_path):
    from pitchscout import glove
    base, fus, uns = clip_models
    idx = fus.index
    y = fus.y
    tracks = {i: fake_track(t, seed=int(i)) for i, t in zip(idx, y)}
    gp = pd.DataFrame({i: glove.glove_pose_features(tr, "R") for i, tr in tracks.items()}).T.loc[idx]
    body = pd.DataFrame([fusion.pose_features(tracks[i], "R") for i in idx], index=idx)
    games = df.loc[idx, "game_pk"].to_numpy()
    # Fake crops: changeups get a brighter glove patch.
    crops = {i: np.full((6, glove.CROP, glove.CROP, 3), 160 if t == "CH" else 90, np.uint8) for i, t in zip(idx, y)}
    pix = pd.DataFrame({i: glove.crop_features(c) for i, c in crops.items()}).T
    res = glove.run_tell_test(gp, pix, body, y, games, positive={"CH"}, negative={"FF"},
                              crops=crops, n_perm=100)
    g = res.sets["Glove (pose)"]
    assert g["auc"] > 0.8 and g["perm_p"] < 0.01
    assert res.sets["Glove (pose)"]["auc"] > res.sets["Body without glove (control)"]["auc"]
    assert g["auc_diff_lo"] > 0 and g["auc_diff_lo"] <= g["auc_diff"] <= g["auc_diff_hi"]
    assert "auc_diff" not in res.sets["Body without glove (control)"]
    assert res.verdict.startswith("Supported")
    assert glove.crop_panel(res, tmp_path / "p.png").exists()
    out = build(tmp_path / "r.html", "Test Pitcher", "R", "2024-04-01", "2024-09-01", df,
                baseline.tendencies(df), base, fus, uns, synthetic=True, tell=res,
                tell_panel=tmp_path / "p.png")
    assert "Glove tell test" in out.read_text()


def test_glove_crops_from_video(tmp_path):
    import cv2
    from pitchscout import glove
    tr = fake_track("FF")
    clip = tmp_path / "c.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(len(tr.frames)):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    c = glove.glove_crops(clip, tr, "R")
    assert c.shape == (6, glove.CROP, glove.CROP, 3)


def test_within_game_permutation_keeps_each_games_labels():
    from pitchscout import glove
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(10), 12)
    yb = rng.integers(0, 2, len(games))
    yp = glove._permute_within(yb, games, rng)
    for g in np.unique(games):
        assert sorted(yp[games == g]) == sorted(yb[games == g])


def test_game_level_confound_fools_free_shuffle_only():
    """Each game has its own fastball rate and its own camera offset, and the offset tracks the
    rate. Nothing separates pitches inside a game, so a real tell test must say no."""
    from pitchscout import glove
    rng = np.random.default_rng(0)
    n_games, per_game = 40, 10
    games = np.repeat(np.arange(n_games), per_game)
    rate = np.where(np.arange(n_games) % 2 == 0, 0.15, 0.85)
    yb = (rng.random(len(games)) < rate[games]).astype(int)
    cam = rate[games] + rng.normal(0, 0.05, n_games)[games]
    X = pd.DataFrame({"cam_x": cam, "noise": rng.normal(size=len(games))})
    m = glove.test_feature_set(X, yb, games, n_perm=60, n_boot=300)
    assert m["auc"] > 0.7
    assert m["perm_p_free"] < 0.05
    assert m["perm_p"] > 0.1
    assert m["auc_lo"] <= m["auc"] <= m["auc_hi"]


def test_cluster_alignment_p_values_are_not_small_on_noise():
    """Random clusters vs random labels: the p-values should spread out, not pile up below 0.05."""
    games = np.repeat(np.arange(20), 10)
    ps = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, len(games))
        c = rng.integers(0, 2, len(games))
        ps.append(unsupervised.alignment_perm_p(y, c, games, n_perm=99, seed=seed)["ari_p"])
    ps = np.array(ps)
    assert (ps < 0.05).mean() <= 0.2
    assert ps.mean() > 0.3


def test_cluster_alignment_p_values_find_planted_split():
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(20), 10)
    y = rng.integers(0, 2, len(games))
    c = np.where(rng.random(len(y)) < 0.85, y, 1 - y)
    p = unsupervised.alignment_perm_p(y, c, games, n_perm=99)
    assert max(p.values()) < 0.05


def test_unsupervised_alignment_reports_p_values(clip_models):
    _, _, uns = clip_models
    for k in ("ari_p", "nmi_p", "purity_p"):
        assert 0 < uns.alignment[k] <= 1


def test_paired_auc_diff_is_zero_for_identical_models():
    from pitchscout import glove
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(30), 8)
    yb = rng.integers(0, 2, len(games))
    p = np.clip(0.5 + 0.2 * (yb - 0.5) + rng.normal(0, 0.2, len(yb)), 0, 1)
    d, lo, hi, r = glove._paired_auc_diff(yb, p, p.copy(), games, n_boot=200)
    assert d == 0 and lo <= 0 <= hi and r > 0.99


def test_verdict_needs_paired_interval_above_zero():
    from pitchscout import glove
    res = glove.TellResult("FF", "SL", 400, 200)
    base = {"auc": 0.62, "auc_lo": 0.56, "auc_hi": 0.68, "perm_p": 0.005}
    res.sets["Body without glove (control)"] = {"auc": 0.55}
    res.sets["Glove (pose)"] = {**base, "auc_diff": 0.07, "auc_diff_lo": -0.01, "auc_diff_hi": 0.15}
    assert glove.verdict(res).startswith("Partly")
    res.sets["Glove (pose)"].update(auc_diff_lo=0.01)
    assert glove.verdict(res).startswith("Supported")


def test_ari_ceiling_rises_with_auc():
    from pitchscout import glove
    c = [glove.ari_ceiling(a, 0.5, 474, n_draws=100) for a in (0.5, 0.6, 0.75, 0.9)]
    assert abs(c[0]) < 0.01
    assert c[0] < c[1] < c[2] < c[3]
    assert 0.005 < c[1] < 0.05  # matches the research note: ~0.02 at AUC 0.60


def test_supervised_ari_beats_gmm_on_strong_signal():
    """Signal in one column, louder noise in the rest: the supervised split finds the labels,
    the label-free GMM follows the noise."""
    from pitchscout import glove
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(30), 10)
    yb = rng.integers(0, 2, len(games))
    X = pd.DataFrame(rng.normal(0, 3, (len(yb), 6)), columns=[f"n{i}" for i in range(6)])
    X["signal"] = yb * 2.0 + rng.normal(size=len(yb))
    m = glove.test_feature_set(X, yb, games, n_perm=0, n_boot=0)
    assert m["sup_ari"] > m["ari"] + 0.2
    assert 0 < m["ari_ceiling"] <= 1


def test_paired_game_bootstrap_is_zero_when_models_match():
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(25), 8)
    loss = rng.exponential(1.0, len(games))
    d, lo, hi = fusion.paired_game_bootstrap(loss, loss.copy(), games, n_boot=500)
    assert d == 0 and lo <= 0 <= hi


def test_paired_game_bootstrap_detects_a_consistent_gain():
    rng = np.random.default_rng(1)
    games = np.repeat(np.arange(25), 8)
    a = rng.exponential(1.0, len(games))
    d, lo, hi = fusion.paired_game_bootstrap(a, a - 0.1, games, n_boot=500)
    assert abs(d - 0.1) < 1e-9 and lo > 0


def test_fusion_reports_paired_vision_gain(clip_models):
    _, fus, _ = clip_models
    g = fus.metrics["stats_plus_vision"]
    assert g["delta_logloss_lo"] <= g["delta_logloss"] <= g["delta_logloss_hi"]
    assert g["delta_accuracy_lo"] <= g["delta_accuracy"] <= g["delta_accuracy_hi"]
    s, f = fus.per_pitch["stats_only"], fus.per_pitch["stats_plus_vision"]
    assert np.isclose(g["delta_logloss"], s["log_loss"].mean() - f["log_loss"].mean())
    assert np.isclose(f["log_loss"].mean(), g["log_loss"], atol=1e-6)


def test_hanley_mcneil_se_matches_note_and_shrinks():
    from pitchscout import glove
    se = glove.hanley_mcneil_se(0.58, 220, 221)
    assert abs(se - 0.027) < 0.001
    assert glove.hanley_mcneil_se(0.58, 500, 500) < se < glove.hanley_mcneil_se(0.58, 100, 100)


def test_min_detectable_gap_shrinks_with_n_and_correlation():
    from pitchscout import glove
    base = glove.min_detectable_auc_diff(0.576, 0.564, 220, 221, r=0.3)
    assert glove.min_detectable_auc_diff(0.576, 0.564, 950, 950, r=0.3) < base
    assert glove.min_detectable_auc_diff(0.576, 0.564, 220, 221, r=0.6) < base
    assert base > 0.012  # the observed wrist-only gap is far below what 441 clips can detect


def test_verdict_flags_underpowered_comparison():
    from pitchscout import glove
    res = glove.TellResult("FF", "SL", 441, 220)
    res.sets["Body without glove (control)"] = {"auc": 0.564}
    res.sets["Glove (pose)"] = {"auc": 0.62, "auc_lo": 0.56, "auc_hi": 0.68, "perm_p": 0.005,
                                "auc_diff": 0.03, "auc_diff_lo": -0.02, "auc_diff_hi": 0.08,
                                "auc_diff_mdd": 0.07}
    v = glove.verdict(res)
    assert v.startswith("Partly") and "underpowered" in v


def _noise_fusion_inputs(seed=0, n_games=60, per_game=8, K=3):
    rng = np.random.default_rng(seed)
    classes = sorted(["FF", "SL", "CH"][:K])  # the pipeline always passes sorted classes
    n = n_games * per_game
    games = np.repeat(np.arange(n_games), per_game)
    prior = rng.dirichlet(np.ones(K) * 2, n)
    y = np.array([rng.choice(classes, p=p) for p in prior])  # prior is calibrated by construction
    pose = pd.DataFrame(rng.normal(size=(n, 30)), columns=[f"l_wrist|x|{i}" for i in range(30)])
    return pose, prior, y, games, classes


def test_offset_fusion_stays_near_prior_with_noise_vision():
    pose, prior, y, games, classes = _noise_fusion_inputs()
    fus = fusion.fit_fusion(pose, prior, y, games, classes)
    m = fus.metrics
    assert m["stats_offset_vision"]["log_loss"] < m["stats_only"]["log_loss"] + 0.03
    assert m["stats_stacked_vision"]["log_loss"] < m["stats_only"]["log_loss"] + 0.05
    for k in ("stats_offset_vision", "stats_stacked_vision"):
        g = m[k]
        assert g["delta_logloss_lo"] <= g["delta_logloss"] <= g["delta_logloss_hi"]
        assert np.allclose(fus.per_pitch[k]["log_loss"].mean(), g["log_loss"], atol=1e-5)



def test_within_game_centering_lets_gmm_find_signal():
    """A loud game-level offset dominates the raw features; centering within game removes it,
    so the GMM can find the pitch split. The probe on the raw embedding does about as well
    as LightGBM on the raw features (both are held back by the offset)."""
    from pitchscout import glove
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(30), 12)
    yb = rng.integers(0, 2, len(games))
    offset = rng.normal(0, 6, (30, 3))[games]
    X = pd.DataFrame(offset + rng.normal(0, 0.5, (len(yb), 3)), columns=["a", "b", "c"])
    X["a"] += yb * 3.0
    X["b"] += yb * 3.0
    m = glove.test_feature_set(X, yb, games, n_perm=0, n_boot=0)
    assert m["ari_centered"] > m["ari"] + 0.3
    assert m["probe_auc_centered"] > 0.9
    assert abs(m["probe_auc"] - m["auc"]) < 0.1
    c = glove.center_within(X.to_numpy(), games)
    assert np.allclose(pd.DataFrame(c).groupby(games).mean().to_numpy(), 0)
