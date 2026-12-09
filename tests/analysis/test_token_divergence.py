import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from open_badger.analysis.channels import (
    AnalysisOptions,
    ChannelAnalyzer,
    LabelSet,
    auroc_scores,
    bootstrap_weights,
    group_statistics,
    matched_label_sets,
    permutation_keys,
    permuted_success,
    relative_divergence,
    scene_pair_mask,
    task_half_assignment,
)
from open_badger.analysis.state import (
    DIM_NAMES,
    StateChannels,
    geodesic_angles,
    load_episode_states,
    relative_rotation_vectors,
    state_layout,
)
from open_badger.analysis.temporal import (
    TemporalConfig,
    fwer_adjusted,
    run_start,
    select_informative,
    temporal_summary,
)
from open_badger.analysis.tokens import (
    TokenGeometry,
    token_distances,
    verification_error,
)
from open_badger.data.latents import LatentCache, clip_end_frames
from scripts import analyze_token_divergence as script

REPO = Path(__file__).resolve().parents[2]


def random_distances(n, k, seed=0):
    rng = np.random.default_rng(seed)
    points = torch.as_tensor(rng.normal(size=(k, n, 3)))
    d = torch.cdist(points, points)
    d.diagonal(dim1=1, dim2=2).zero_()
    return d


def brute_means(d, success, ws=None, wf=None):
    n = len(success)
    ws = success.astype(float) if ws is None else ws
    wf = (~success).astype(float) if wf is None else wf
    ss = ff = sf = nss = nff = nsf = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if i < j:
                ss += ws[i] * ws[j] * d[i, j]
                nss += ws[i] * ws[j]
                ff += wf[i] * wf[j] * d[i, j]
                nff += wf[i] * wf[j]
            sf += ws[i] * wf[j] * d[i, j]
            nsf += ws[i] * wf[j]
    return ss / nss, ff / nff, sf / nsf


def brute_auroc(d, success):
    n = len(success)
    score = np.zeros(n)
    for i in range(n):
        s = [j for j in range(n) if success[j] and j != i]
        f = [j for j in range(n) if not success[j] and j != i]
        score[i] = d[i, s].mean() - d[i, f].mean()
    wins = 0.0
    for i in np.flatnonzero(~success):
        for j in np.flatnonzero(success):
            wins += 1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0
    return wins / ((~success).sum() * success.sum())


# ---- distances --------------------------------------------------------------------------------


def test_token_distances_are_per_token_exact_and_independent_of_method():
    torch.manual_seed(0)
    x = torch.randn(6, 5, 40).to(torch.bfloat16)
    reference = (x[:, None].double() - x[None, :].double()).abs().mean(-1).permute(2, 0, 1)
    for method in ("cdist", "tiled"):
        d = token_distances(x, slice(1, 4), method=method, block=4, feature_chunk=16)
        assert d.dtype == torch.float32 and d.shape == (3, 6, 6)
        assert torch.allclose(d.double(), reference[1:4], rtol=1e-4, atol=1e-6)
        assert torch.equal(d, d.transpose(1, 2)) and (d.diagonal(dim1=1, dim2=2) == 0).all()
        error = verification_error(x, slice(1, 4), d, 20, torch.Generator().manual_seed(0))
        assert error < 1e-4


def test_geometry_orders_tokens_as_camera_tubelet_row_column():
    geometry = TokenGeometry(("a", "b", "c"), 2, 16, 16)
    assert geometry.count == 1536 and geometry.per_camera == 512
    assert geometry.locate(0) == (0, 0, 0, 0) and geometry.locate(255) == (0, 0, 15, 15)
    assert geometry.locate(256) == (0, 1, 0, 0) and geometry.locate(512) == (1, 0, 0, 0)
    assert geometry.index(2, 1, 3, 4) == 2 * 512 + 256 + 3 * 16 + 4
    assert geometry.grids(np.zeros((5, 1536))).shape == (5, 3, 2, 16, 16)
    meta = {"camera_keys": ["a", "b", "c"], "history_steps": 4, "tubelet_size": 2, "image_size": [256, 256],
            "patch_size": 16, "tokens_per_camera": 512}
    assert TokenGeometry.from_meta(meta) == geometry
    with pytest.raises(ValueError, match="tokens per camera"):
        TokenGeometry.from_meta({**meta, "tokens_per_camera": 100})


# ---- statistics kernel ------------------------------------------------------------------------


def test_class_means_and_loo_auroc_match_brute_force():
    n, k = 11, 3
    d = random_distances(n, k)
    success = np.array([True, False, True, True, False, False, True, False, True, False, True])
    s = torch.as_tensor(success)
    labels = LabelSet(s[None].double(), (~s)[None].double(), True)
    stats = group_statistics(d, labels, scene_pair_mask(None, n), want_auroc=True, chunk=4, squared=d * d)
    for c in range(k):
        ref = brute_means(d[c].numpy(), success)
        got = [stats[f"mean_{key}"][0, c].item() for key in ("ss", "ff", "sf")]
        np.testing.assert_allclose(got, ref, rtol=1e-12)
        assert stats["auroc"][0, c].item() == pytest.approx(brute_auroc(d[c].numpy(), success), abs=1e-12)
    div = relative_divergence(stats)
    within = 0.5 * (stats["mean_ss"] + stats["mean_ff"])
    torch.testing.assert_close(div["abs_div"], stats["mean_sf"] - within)
    torch.testing.assert_close(div["rel_div"], div["abs_div"] / within)


def test_within_class_mean_weights_both_classes_equally():
    # 2 successes far apart, 4 failures close together: pooled within-class mean would be dominated by failures.
    positions = np.array([0.0, 10.0, 100.0, 100.1, 100.2, 100.3])
    success = np.array([True, True, False, False, False, False])
    d = torch.as_tensor(np.abs(positions[:, None] - positions[None]))[None]
    s = torch.as_tensor(success)
    stats = group_statistics(d, LabelSet(s[None].double(), (~s)[None].double(), True), scene_pair_mask(None, 6), want_auroc=False, chunk=4)
    assert stats["mean_ss"][0, 0].item() == pytest.approx(10.0)
    assert relative_divergence(stats)["within"][0, 0].item() == pytest.approx(0.5 * (10.0 + 1.0 / 6))


def test_bootstrap_weights_equal_explicit_resampling_without_self_pairs():
    n, k = 9, 1
    d = random_distances(n, k, seed=3)
    success = np.array([True, True, True, True, False, False, False, False, False])
    boot = bootstrap_weights(success, 5, seed=1)
    assert boot.ws.sum(1).tolist() == [4.0] * 5 and boot.wf.sum(1).tolist() == [5.0] * 5
    stats = group_statistics(d, boot, scene_pair_mask(None, n), want_auroc=False, chunk=2)
    for r in range(5):
        ws, wf = boot.ws[r].numpy(), boot.wf[r].numpy()
        # Expand multiplicities into copies; copies of one episode are not a pair.
        copies_s = [i for i in range(n) for _ in range(int(ws[i]))]
        copies_f = [i for i in range(n) for _ in range(int(wf[i]))]
        ss = [d[0, a, b].item() for x, a in enumerate(copies_s) for b in copies_s[x + 1:] if a != b]
        sf = [d[0, a, b].item() for a in copies_s for b in copies_f]
        assert stats["mean_ss"][r, 0].item() == pytest.approx(np.mean(ss)) or not ss
        assert stats["mean_sf"][r, 0].item() == pytest.approx(np.mean(sf))


def test_permutations_keep_outcome_counts_and_are_coherent_across_the_active_set():
    keys = permutation_keys(0, 50, 12)
    success = np.array([True] * 5 + [False] * 7)
    perm = permuted_success(keys, success)
    assert perm.sum(1).tolist() == [5] * 50 and perm.any(0).all() and not perm.all(0).any()
    again = permuted_success(keys, success)
    assert torch.equal(perm, again)
    blocks = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    blocked = permuted_success(keys, success, blocks)
    for b in range(3):
        assert (blocked[:, blocks == b].sum(1) == success[blocks == b].sum()).all()


def test_halves_matched_sets_and_scene_pairs():
    success = np.array([True] * 8 + [False] * 14)
    in_a = task_half_assignment(success, 3, seed=2)
    assert in_a.shape == (3, 22) and (in_a[:, success].sum(1) == 4).all() and (in_a[:, ~success].sum(1) == 7).all()
    assert not np.array_equal(in_a[0], in_a[1])
    matched = matched_label_sets(success, 4, seed=0)
    assert matched.ws.sum(1).tolist() == [8] * 4 and matched.wf.sum(1).tolist() == [8] * 4
    mask = scene_pair_mask(np.array(["a", "a", "b"]), 3)
    assert mask.tolist() == [[False, True, False], [True, False, False], [False, False, False]]


def test_auroc_handles_ties_and_missing_classes():
    score = torch.tensor([[[1.0, 1.0, 1.0, 2.0, 0.0]]])
    fail = torch.tensor([[[True, True, False, False, False]]])
    succ = ~fail
    # failure scores [1, 1] vs success [1, 2, 0]: wins 0.5 + 0 + 1 per failure.
    assert auroc_scores(score, fail, succ).item() == pytest.approx(1.5 / 3)
    assert torch.isnan(auroc_scores(score, fail & False, succ)).all()


def make_analyzer(success, k, **kwargs):
    options = AnalysisOptions(bootstrap=40, permutations=200, knn_permutations=60, knn_ks=(1, 3), headline_knn=3,
                              halves=2, matched=4, min_per_class=4, token_chunk=2, replicate_chunk=64, **kwargs)
    keys = permutation_keys(1, 200, len(success))
    halves = task_half_assignment(success, 2, 5)
    return ChannelAnalyzer(success, keys, options, torch.device("cpu"), halves=halves, channels=k, seed=3)


def test_planted_signal_is_detected_and_uninformative_channels_stay_near_the_null():
    rng = np.random.default_rng(0)
    n, k = 40, 12
    success = np.arange(n) % 2 == 0
    # Channel 0: failures sit at a different place; the others carry no outcome information.
    points = rng.normal(size=(k, n, 4))
    points[0, ~success] += 1.5
    p = torch.as_tensor(points)
    d = torch.cdist(p, p, p=1.0) / 4
    analyzer = make_analyzer(success, k)
    analyzer.process(d.float(), slice(0, k))
    out = analyzer.finish()
    assert out["rel_div"][0] > 0.2 and out["rel_div_z"][0] > 4 and out["rel_div_p_perm"][0] < 0.02
    assert out["auroc"][0] > 0.85 and out["knn_auroc_k3"][0] > 0.8
    assert out["nn_fail_given_fail_k3"][0] > 0.8 and out["nn_fail_given_success_k3"][0] < 0.35
    assert out["rel_div_ci_lo"][0] > 0 and out["rel_div_boot_se"][0] > 0
    assert out["half_auroc"].shape == (4, k) and out["matched_rel_div_mean"][0] > 0.2
    noise = np.arange(1, k)
    assert np.abs(out["rel_div_z"][noise]).max() < 4 and np.mean(out["rel_div_p_perm"][noise] < 0.05) < 0.4
    assert out["rel_div_max_abs_z_perm"].shape == (200,) and out["auroc_null_quantiles"].shape == (4, k)
    assert (out["pair_std_ss"] > 0).all() and np.allclose(out["within"], 0.5 * (out["mean_ss"] + out["mean_ff"]))


def test_scene_restricted_divergence_uses_only_same_scene_pairs():
    n = 24
    success = np.arange(n) % 2 == 0
    scenes = np.repeat(np.arange(4), 6)
    rng = np.random.default_rng(1)
    base = rng.normal(size=(1, n, 3)) + np.repeat(np.arange(4), 6)[None, :, None] * 5.0  # scenes far apart
    p = torch.as_tensor(base)
    d = torch.cdist(p, p, p=1.0)
    options = AnalysisOptions(bootstrap=0, permutations=60, knn_permutations=0, halves=0, matched=0, min_per_class=4,
                              min_scene_pairs=5, token_chunk=4)
    analyzer = ChannelAnalyzer(success, permutation_keys(0, 60, n), options, torch.device("cpu"), scenes=scenes, channels=1, knn=False)
    analyzer.process(d.float(), slice(0, 1))
    out = analyzer.finish()
    assert abs(out["scene_rel_div"][0]) < 0.5 < out["mean_sf"][0] / out["within"][0]
    assert "scene_rel_div_z" in out and out["scene_rel_div_p_perm"][0] > 0.01
    sparse = np.arange(n)
    thin = ChannelAnalyzer(success, permutation_keys(0, 60, n), options, torch.device("cpu"), scenes=sparse, channels=1, knn=False)
    assert thin.scene_pairs is None and thin.scene_counts["scene_pairs_sf"] == 0


# ---- state ------------------------------------------------------------------------------------


def yaw(angle):
    return torch.tensor([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)], dtype=torch.float64)


def test_orientation_distance_is_sign_invariant_geodesic_and_periodic():
    q = torch.stack([yaw(0.1), -yaw(0.1), yaw(0.1 + np.pi / 2), yaw(2 * np.pi - 0.1)])
    angles = geodesic_angles(q)
    assert angles[0, 1].item() == pytest.approx(0.0, abs=1e-12)
    assert angles[0, 2].item() == pytest.approx(np.pi / 2)
    assert angles[0, 3].item() == pytest.approx(0.2)  # 0.1 and -0.1 rad, across the wrap
    now, before = yaw(0.7)[None], yaw(0.2)[None]
    assert relative_rotation_vectors(now, before)[0].tolist() == pytest.approx([0.0, 0.0, 0.5])
    assert relative_rotation_vectors(-now, before)[0].tolist() == pytest.approx([0.0, 0.0, 0.5])


def fake_state(n, rng):
    state = torch.zeros(n, 16, dtype=torch.float64)
    state[:, 0:3] = torch.as_tensor(rng.normal(size=(n, 3)))
    state[:, 3:7] = torch.stack([yaw(a) for a in rng.uniform(0, 6, size=n)])
    state[:, 7:10] = torch.as_tensor(rng.normal(size=(n, 3)))
    state[:, 10:14] = torch.nn.functional.normalize(torch.as_tensor(rng.normal(size=(n, 4))), dim=-1)
    state[:, 14] = torch.as_tensor(rng.uniform(0, 0.04, size=n))
    state[:, 15] = -state[:, 14]
    return state


def test_state_channels_cover_dimensions_groups_vectors_and_motion():
    rng = np.random.default_rng(0)
    channels = StateChannels([4, 16])
    assert len(channels.names) == 16 + 5 + 2 + 2 * 6 and channels.names[:3] == DIM_NAMES[:3]
    now = fake_state(8, rng)
    before = {4: now + 0.01, 16: now - 0.02}
    parts = channels.components(now, before)
    scales = {name: float(matrix.sum() / (8 * 7)) for name, matrix in parts.items()}
    stack = channels.channels(parts, scales)
    assert stack.shape == (len(channels.names), 8, 8)
    assert torch.allclose(stack[channels.names.index("base_position_x")], (now[:, 0:1] - now[:, 0][None]).abs())
    assert torch.allclose(stack[channels.names.index("eef_position")][0, 1], (now[0, 7:10] - now[1, 7:10]).norm())
    # Identical displacements give zero motion distance regardless of where the robot is.
    shifted = channels.components(now, {4: now - 0.05, 16: now - 0.05})
    assert torch.allclose(shifted["d4/eef_position"], torch.zeros(8, 8, dtype=torch.float64), atol=1e-12)
    assert set(channels.units()) == set(channels.names) and channels.units()["eef_rotation"] == "rad"
    assert [row["name"] for row in state_layout()] == list(DIM_NAMES)


def write_states(root, episodes):
    rows = {"index": [], "episode_index": [], "frame_index": [], "observation.state": []}
    counter = 0
    for episode, states in episodes.items():
        for frame, value in enumerate(states):
            rows["index"].append(counter)
            rows["episode_index"].append(episode)
            rows["frame_index"].append(frame)
            rows["observation.state"].append(value.tolist())
            counter += 1
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(rows), root / "data/chunk-000/file-000.parquet")


def test_states_load_in_frame_order_at_full_precision(tmp_path):
    rng = np.random.default_rng(0)
    episodes = {3: rng.normal(size=(5, 16)), 7: rng.normal(size=(4, 16)), 9: rng.normal(size=(3, 16))}
    write_states(tmp_path, episodes)
    loaded = load_episode_states(tmp_path, [7, 3])
    assert set(loaded) == {3, 7} and loaded[3].dtype == np.float64
    np.testing.assert_array_equal(loaded[3], episodes[3])
    with pytest.raises(ValueError, match="No state rows"):
        load_episode_states(tmp_path, [3, 42])


# ---- temporal ---------------------------------------------------------------------------------


def test_run_start_and_fwer_adjustment():
    assert run_start(np.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=bool), 3) == 4
    assert run_start(np.array([1, 1, 0, 1], dtype=bool), 3) is None
    z = np.array([[0.5, 5.0, 1.0], [np.nan, np.nan, np.nan]])
    null_max = np.vstack([np.linspace(1, 4, 100), np.full(100, np.nan)])
    p_step, p_task = fwer_adjusted(z, null_max, np.array([True, False]))
    assert p_step[0, 1] == pytest.approx(1 / 101) and p_step[0, 0] > 0.9
    assert np.isnan(p_step[1]).all() and p_task[0, 1] == pytest.approx(1 / 101)


def test_temporal_summary_finds_onset_persistence_and_recovery():
    frames = np.arange(0, 160, 16)
    rel = np.array([0.0, 0.01, 0.1, 0.12, 0.15, 0.14, 0.02, 0.01, 0.0, 0.0])
    z = rel * 40
    p = np.array([0.9, 0.5, 0.01, 0.01, 0.01, 0.01, 0.4, 0.5, 0.6, 0.7])
    auroc = 0.5 + rel
    s = temporal_summary(frames, rel, z, p, auroc, TemporalConfig(alpha=0.05, sustained_steps=3))
    assert s["first_reliable_frame"] == 32 and s["first_sustained_frame"] == 32
    assert s["peak_frame"] == 64 and s["peak_rel_div"] == pytest.approx(0.15)
    assert s["recovered"] and s["recovery_frame"] == 96 and s["retention"] == pytest.approx(0.0)
    empty = temporal_summary(frames, rel * np.nan, z, p * np.nan, auroc, TemporalConfig())
    assert empty["n_eligible"] == 0
    brief = temporal_summary(frames, rel, z, np.where(np.arange(10) == 3, 0.01, 0.9), auroc, TemporalConfig(sustained_steps=3))
    assert np.isnan(brief["first_sustained_frame"]) and brief["first_reliable_frame"] == 48


def test_selection_on_one_half_generalizes_to_the_other_only_for_real_signal():
    rng = np.random.default_rng(0)
    t, k = 8, 300
    frames = np.arange(t) * 16
    half = 0.5 + 0.03 * rng.normal(size=(t, 4, k))
    half[:, :, :10] += 0.2  # ten tokens informative in both halves of both splits
    result = select_informative(half, frames, np.ones(t, bool), 0, TemporalConfig(selection_top=10, selection_null_sets=300), seed=0)
    assert set(result["tokens"]) == set(range(10))
    a_to_b = result["A_to_B"]
    assert a_to_b["held_out_score"] > 0.15 and a_to_b["held_out_percentile_among_random"] > 0.99
    assert a_to_b["rank_correlation_all_tokens"] > 0.0
    assert result["weights"].sum() == pytest.approx(1.0)
    noise = 0.5 + 0.03 * rng.normal(size=(t, 4, k))
    null = select_informative(noise, frames, np.ones(t, bool), 0, TemporalConfig(selection_top=10, selection_null_sets=300), seed=0)
    # Tokens picked for looking good on half A are no better than random on half B.
    assert null["A_to_B"]["held_out_score"] < null["A_to_B"]["selection_score"] / 2
    assert null["A_to_B"]["held_out_percentile_among_random"] < 0.99


# ---- end to end on a fake dataset ---------------------------------------------------------------

TASKS = ["CoffeeSetupMug", "OpenDrawer"]
CAMERAS = ["observation.images.robot0_agentview_left", "observation.images.robot0_agentview_right",
           "observation.images.robot0_eye_in_hand"]


def fake_repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    shutil.copytree(REPO / "configs", root / "configs")
    dataset = root / "datasets/robocasa-atomic-17"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text(json.dumps({"fps": 20}))
    cache_dir = root / "datasets/robocasa-atomic-17-vjepa256"
    LatentCache.write_meta(cache_dir, {
        "camera_keys": CAMERAS, "history_steps": 4, "history_stride": 4, "anchor_stride": 16, "horizon": 16,
        "tokens_per_camera": 2, "embed_dim": 4,
    })
    cache = LatentCache(cache_dir)
    rng = np.random.default_rng(0)
    episodes, test, states, index = {}, [], {}, 0
    for task_number, task in enumerate(TASKS):
        for n in range(30):
            split = "valid" if n == 29 else "train"
            human = n == 28
            success = n % 2 == 0
            length = 100 + 4 * (n % 7) if not success else 60 + 5 * (n % 9)
            first = length - 3 if success else None
            full = length + (3 if success else 0)
            episodes[str(index)] = {
                "success": success, "first_success_frame": first, "length": full, "split": split, "task": task,
                "source": "human" if human else "rollout", "policy": "human" if human else "gr00tFMPretrainAll",
                "layout_id": n % 3, "style_id": n,
            }
            if n == 27:
                test.append(index)
            labeled = first + 1 if success else length
            frames = clip_end_frames(labeled, 16, 16)
            center = 0.0 if success else 1.0
            cache.write_episode(index, torch.tensor(center + 0.05 * rng.normal(size=(len(frames), 3, 2, 4)), dtype=torch.bfloat16))
            table = np.zeros((full, 16))
            table[:, 3:7] = [0, 0, 0, 1]
            table[:, 10:14] = [1, 0, 0, 0]
            table[:, 0:3] = rng.normal(size=3) * 0.1 + np.linspace(0, 1, full)[:, None] * 0.3
            table[:, 7:10] = (0.0 if success else 0.5) + 0.02 * rng.normal(size=(full, 3))
            table[:, 14] = 0.02
            table[:, 15] = -0.02
            states[index] = table
            index += 1
    write_states(dataset, states)
    (dataset / "meta/episode_outcomes.json").write_text(json.dumps({"episodes": episodes}))
    (dataset / "meta/critic_split.json").write_text(json.dumps({"test_episodes": test}))
    config = yaml.safe_load((REPO / "configs/analysis/token_divergence.yaml").read_text())
    config["output_root"] = "outputs/token_divergence"
    config["tokens"] = {"temporal": 2, "rows": 1, "cols": 1}
    config["distance"].update(device="cpu", method="tiled", io_threads=2, verify_samples=4)
    config["statistics"].update(bootstrap=20, permutations=60, knn_permutations=20, knn_ks=[1, 3], headline_knn=3,
                                halves=2, matched=3, min_per_class=4, token_chunk=3, replicate_chunk=32, min_scene_pairs=3)
    config["state"]["deltas"] = [4, 16]
    config["temporal"].update(sustained_steps=2)
    config["selection"].update(top_tokens=3, null_sets=50)
    config["plots"].update(curve_tokens=4, dpi=40, animate=True, frames_overlay=False)
    config["task_sets"]["two"] = TASKS
    path = root / "token.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(script, "REPO_ROOT", root)
    return root, path


def run(path, *stages, extra=()):
    return script.main(["--config", str(path), "--task-set", "two", "--stage", *stages, *extra])


def test_pipeline_end_to_end_excludes_humans_resumes_and_finds_the_planted_difference(tmp_path, monkeypatch, capsys):
    root, config = fake_repo(tmp_path, monkeypatch)
    run(config, "visual", "state")
    out = root / "outputs/token_divergence"
    visual = out / "visual/CoffeeSetupMug"
    files = sorted(visual.glob("t*.npz"))
    assert len(files) >= 3
    outcomes = json.loads((root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json").read_text())["episodes"]
    humans = {int(k) for k, v in outcomes.items() if v["source"] == "human"}
    first = np.load(files[0])
    assert first["eligible"] and first["rel_div"].shape == (6,) and first["D_groups"].shape[0] == 6
    assert not (set(first["episodes"].tolist()) & humans) and first["n_success"] + first["n_failure"] == len(first["episodes"])
    assert (first["rel_div"] > 0).all() and (first["auroc"] > 0.9).all() and first["rel_div_p_perm"].max() < 0.1
    assert str(first["info_method"]) == "tiled" and float(first["info_max_relative_error_vs_float64"]) < 1e-4
    ineligible = [np.load(f) for f in files if not np.load(f)["eligible"]]
    assert ineligible and all("rel_div" not in f.files for f in ineligible)

    stamps = {f: f.stat().st_mtime_ns for f in files}
    run(config, "visual", "state")
    assert {f: f.stat().st_mtime_ns for f in files} == stamps

    state_first = np.load(out / "state/CoffeeSetupMug" / files[0].name)
    names = StateChannels([4, 16]).names
    assert state_first["rel_div"].shape == (len(names),) and state_first["D_vector_proper"].shape == first["D_all"].shape
    assert state_first["rel_div"][names.index("eef_position_x")] > 0.5
    # Motion over an interval longer than the elapsed frames is undefined, not zero.
    assert np.isnan(state_first["rel_div"][names.index("d16/eef_position")]) and np.isnan(state_first["auroc"][names.index("d4/vector")])
    assert np.isfinite(state_first["rel_div"][names.index("eef_position")])
    layout = json.loads((out / "state/layout.json").read_text())
    assert [c["name"] for c in layout["components"]] == list(DIM_NAMES)
    stats = json.loads((out / "state/CoffeeSetupMug/statistics.json").read_text())
    assert stats["components"][7]["name"] == "eef_position_x"

    run(config, "select", "informative", "joint", "temporal")
    selection = json.loads((out / "selection/CoffeeSetupMug.json").read_text())
    assert len(selection["selected"]["tokens"]) == 3 and len(selection["all_splits"]) == 2
    assert next(iter((out / "informative/CoffeeSetupMug").glob("t*.npz")))
    joint = np.load(next(iter(sorted((out / "joint/CoffeeSetupMug").glob("t*.npz")))))
    assert joint["alphas"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0] and joint["complete__auroc"].shape == (5,)
    assert (joint["complete__auroc"] > 0.9).all()
    tokens = pd.read_csv(out / "temporal/temporal_tokens.csv")
    assert set(tokens["task"]) == set(TASKS) and len(tokens) == 2 * 6 and tokens["n_eligible"].max() >= 3
    assert (out / "temporal/token_consistency.csv").is_file() and (out / "temporal/temporal_state.csv").is_file()
    long = pd.read_csv(out / "temporal/series_state_CoffeeSetupMug.csv")
    assert {"mean_ss", "mean_sf", "rel_div", "rel_div_z", "auroc"} <= set(long.columns) and set(long["channel"]) == set(names)


def test_run_requires_a_source_filter_and_refuses_unknown_provenance(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    data = root / "configs/data/robocasa_predictive_critic.yaml"
    text = data.read_text()
    data.write_text(text.replace("source_filter:", "unused_filter:"))
    with pytest.raises(ValueError, match="source_filter"):
        run(config, "visual")
    data.write_text(text)
    outcomes = root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json"
    document = json.loads(outcomes.read_text())
    del document["episodes"]["3"]["policy"]
    outcomes.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="no known source and policy"):
        run(config, "visual")


def test_benchmark_and_precision_report_costs_and_bf16_limits(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    run(config, "benchmark")
    report = json.loads((root / "outputs/token_divergence/benchmark.json").read_text())
    assert report["task"] == "CoffeeSetupMug" and report["episodes"] >= 8 and "tiled" in report["methods"]
    assert report["estimate_selected_tasks"]["timesteps"] > 0 and report["bytes_per_timestep_file"] > 0
    assert report["estimate_selected_tasks"]["all_token_pair_distances_tib"] > 0
    run(config, "precision")
    precision = json.loads((root / "outputs/token_divergence/precision.json").read_text())
    assert precision["bf16"]["explicit_mantissa_bits"] == 7
    assert precision["relative_divergence"]["std_of_change_after_extra_rounding"] >= 0
    assert not list((root / "outputs/token_divergence/visual").glob("_benchmark*"))


def test_plots_are_regenerated_from_saved_statistics(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    root, config = fake_repo(tmp_path, monkeypatch)
    run(config, "visual", "state", "select", "informative", "joint", "temporal")
    run(config, "plots")
    plots = root / "outputs/token_divergence/plots/CoffeeSetupMug"
    for name in ("population.png", "timestep_by_token_relative_divergence.png", "timestep_by_token_z_score.png", "token_curves.png",
                 "token_curves_smoothed.png", "state_dimensions.png", "state_groups.png", "state_motion_d4.png",
                 "auroc_visual_state_combined.png", "observed_vs_noise_floor.png", "neighbor_composition.png",
                 "animations/relative_divergence_consistent.gif", "animations/relative_divergence_fine.gif"):
        assert (plots / name).is_file(), name
    assert list((plots / "heatmaps/consistent").glob("t*.png")) and list((plots / "heatmaps/fine").glob("t*.png"))
    assert (root / "outputs/token_divergence/plots/macro/auroc_macro.png").is_file()
