""""""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from open_badger.analysis.divergence import run as script
from open_badger.analysis.divergence.channels import (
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
from open_badger.analysis.divergence.populations import (
    GROUPS,
    build_population_plans,
    classify_episode,
    speed_summary,
)
from open_badger.analysis.divergence.reference import (
    ReferenceAnalyzer,
    human_pair_statistics,
)
from open_badger.analysis.divergence.state import (
    DIM_NAMES,
    StateChannels,
    geodesic_angles,
    load_episode_states,
    relative_rotation_vectors,
    state_layout,
)
from open_badger.analysis.divergence.temporal import (
    TemporalConfig,
    fwer_adjusted,
    run_start,
    select_informative,
    temporal_summary,
)
from open_badger.analysis.divergence.tokens import (
    TokenGeometry,
    token_distances,
    verification_error,
)
from open_badger.data.latents import LatentCache, clip_end_frames

REPO = Path(__file__).resolve().parents[3]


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
            human = n in (22, 24, 26, 28)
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
    config = yaml.safe_load((REPO / "configs/analysis/all_episode_divergence.yaml").read_text())
    config["output_root"] = "outputs/divergence"
    config["tokens"] = {"temporal": 2, "rows": 1, "cols": 1}
    config["distance"].update(device="cpu", method="tiled", io_threads=2, verify_samples=4)
    config["statistics"].update(bootstrap=20, permutations=60, knn_permutations=20, knn_ks=[1, 3], headline_knn=3,
                                halves=2, matched=3, min_per_class=4, token_chunk=3, replicate_chunk=32, min_scene_pairs=3)
    config["state"]["deltas"] = [4, 16]
    config["temporal"].update(sustained_steps=2)
    config["selection"].update(top_tokens=3, null_sets=50)
    config["plots"].update(curve_tokens=4, dpi=40, animate=True, frames_overlay=False)
    config["task_sets"]["two"] = TASKS
    config["reference"]["min_humans"] = 2
    path = root / "token.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(script, "REPO_ROOT", root)
    return root, path


def run(path, *stages, extra=()):
    return script.main(["--config", str(path), "--task-set", "two", "--device", "cpu", "--stage", *stages, *extra])


def test_pipeline_end_to_end_keeps_humans_as_reference_resumes_and_finds_the_planted_difference(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    assert run(config, "visual", "state", "joint", "cohort", "temporal", "reference") == 0
    out = root / "outputs/divergence"
    files = sorted((out / "all/visual/CoffeeSetupMug").glob("t*.npz"))
    assert len(files) >= 3
    outcomes = json.loads((root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json").read_text())["episodes"]
    humans = {int(k) for k, v in outcomes.items() if v["source"] == "human"}
    first = np.load(files[0])
    assert not (set(first["episodes"].tolist()) & humans)
    assert (first["rel_div"] > 0).all() and (first["auroc"] > 0.9).all()
    stamps = {f: f.stat().st_mtime_ns for f in files}
    assert run(config, "visual") == 0
    assert {f: f.stat().st_mtime_ns for f in files} == stamps
    assert next(iter((out / "all/joint/CoffeeSetupMug").glob("t*.npz")))
    assert (out / "all/temporal/temporal_tokens.csv").is_file() and (out / "train/temporal/temporal_tokens.csv").is_file()
    assert (out / "cohort/channels.json").is_file() and any((out / "all/reference").iterdir())


def test_run_refuses_unknown_provenance(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    outcomes = root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json"
    document = json.loads(outcomes.read_text())
    del document["episodes"]["3"]["policy"]
    outcomes.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        run(config, "visual")


def record(episode, source="rollout", policy="gr00t_n1", success=True, split="train", layout="L0", length=64, task="T"):
    return {"task": task, "source": source, "policy": policy, "success": success, "split": split, "layout_id": layout,
            "length": length, "first_success_frame": length - 5 if success else None, "episode": episode}


def test_classification_is_strict():
    prefixes = ["gr00t"]
    assert classify_episode(1, record(1, source="human", policy="teleop"), prefixes) == "H"
    assert classify_episode(2, record(2), prefixes) == "S"
    assert classify_episode(3, record(3, success=False), prefixes) == "F"
    with pytest.raises(ValueError, match="unsuccessful|not recorded"):
        classify_episode(4, record(4, source="human", policy="teleop", success=False), prefixes)
    with pytest.raises(ValueError, match="no known source"):
        classify_episode(5, record(5, source=None), prefixes)
    with pytest.raises(ValueError, match="no known source"):
        classify_episode(6, record(6, policy=None), prefixes)
    with pytest.raises(ValueError, match="not one of"):
        classify_episode(7, record(7, policy="other_policy"), prefixes)


def plans():
    records = {
        0: record(0, source="human", policy="teleop", length=40, layout="A"),
        1: record(1, source="human", policy="teleop", length=44, layout="B", split="test"),
        2: record(2, length=80, layout="A"),
        3: record(3, success=False, length=100, layout="B"),
        4: record(4, length=70, layout="A", split="val"),
        5: record(5, success=False, length=90, layout="A"),
        9: record(9, length=50, task="Other"),
    }
    return build_population_plans(records, [5], ["T"], ["T", "Other"], anchor_stride=16, horizon=16, policy_prefixes=["gr00t"]), records


def test_plan_groups_and_training_pool():
    [plan], records = plans()
    assert plan.episodes == (0, 1, 2, 3, 4, 5)
    assert plan.groups == ("H", "H", "S", "F", "S", "F")
    assert plan.in_train == (True, False, True, True, False, False)
    assert plan.rollouts(True) == [2, 3] and plan.rollouts(False) == [2, 3, 4, 5]
    assert plan.humans(True) == [0] and plan.humans(False) == [0, 1]
    assert plan.lengths[2] == records[2]["first_success_frame"] + 1 and plan.lengths[3] == 100
    assert plan.layouts == ("A", "B", "A", "B", "A", "A")


def test_unknown_provenance_stops_the_plan():
    records = {0: record(0, source="human", policy="teleop"), 1: record(1, policy="mystery")}
    with pytest.raises(ValueError, match="not one of"):
        build_population_plans(records, [], ["T"], ["T"], anchor_stride=16, horizon=16, policy_prefixes=["gr00t"])


def test_speed_summary_has_every_group():
    [plan], _ = plans()
    summary = speed_summary(plan)
    assert set(summary) == set(GROUPS) and summary["H"]["n"] == 2 and summary["F"]["median"] == 95.0


def test_human_pair_statistics_match_brute_force():
    d = torch.rand(3, 6, 6, dtype=torch.float64)
    d = (d + d.transpose(1, 2)) / 2
    out = human_pair_statistics(d)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    for k in range(3):
        values = np.array([d[k, i, j].item() for i, j in pairs])
        assert out["mean_hh"][k] == pytest.approx(values.mean())
        assert out["pair_std_hh"][k] == pytest.approx(values.std())


def auroc_brute(score, success):
    fails, wins = score[~success], score[success]
    return float(np.mean([(f > s) + 0.5 * (f == s) for f in fails for s in wins]))


@pytest.fixture
def reference_case():
    generator = np.random.default_rng(0)
    success = np.array([True] * 8 + [False] * 8)
    layouts = np.array(["A", "B"] * 8)
    human_layouts = np.array(["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"])
    d = torch.as_tensor(generator.random((3, 16, 10)) + success[None, :, None] * -0.2, dtype=torch.float32)
    options = AnalysisOptions(bootstrap=40, permutations=80, halves=2, matched=3, min_per_class=3, min_scene_pairs=4, seed=3)
    keys = permutation_keys(1, 80, 16)
    analyzer = ReferenceAnalyzer(success, keys, options, torch.device("cpu"), humans=10, rollout_scenes=layouts,
                                 human_scenes=human_layouts, halves=task_half_assignment(success, 2, 7), seed=5, channels=3)
    analyzer.process(d, slice(0, 3))
    return analyzer.finish(), d.double().numpy(), success, layouts, human_layouts


def test_reference_statistics_match_brute_force(reference_case):
    out, d, success, layouts, human_layouts = reference_case
    for k in range(3):
        hs, hf = d[k][success], d[k][~success]
        assert out["mean_hs"][k] == pytest.approx(hs.mean()) and out["mean_hf"][k] == pytest.approx(hf.mean())
        assert out["abs_div"][k] == pytest.approx(hf.mean() - hs.mean())
        assert out["rel_div"][k] == pytest.approx((hf.mean() - hs.mean()) / hs.mean())
        assert out["pair_std_hs"][k] == pytest.approx(hs.std())
        assert out["auroc"][k] == pytest.approx(auroc_brute(d[k].mean(1), success))
        same = layouts[:, None] == human_layouts[None, :]
        same_s, same_f = d[k][success][same[success]].mean(), d[k][~success][same[~success]].mean()
        assert out["scene_rel_div"][k] == pytest.approx((same_f - same_s) / same_s)


def test_reference_noise_floor_and_intervals_are_consistent(reference_case):
    out = reference_case[0]
    assert (out["rel_div_p_perm"] > 0).all() and (out["rel_div_p_perm"] <= 1).all()
    assert out["rel_div_max_abs_z_perm"].shape == (80,)
    assert (out["rel_div_ci_lo"] < out["rel_div_ci_hi"]).all()
    assert out["rel_div"].max() > 0.2 and out["auroc"].min() > 0.6
    assert np.isfinite(out["half_rel_div"]).all() and np.isfinite(out["matched_rel_div_mean"]).all()


def test_reference_permutations_leave_humans_fixed():
    generator = np.random.default_rng(1)
    success = np.array([True] * 6 + [False] * 6)
    d = torch.as_tensor(generator.random((1, 12, 7)), dtype=torch.float32)
    options = AnalysisOptions(bootstrap=0, permutations=300, halves=0, matched=0, min_per_class=3, scene_key=None, seed=1)
    analyzer = ReferenceAnalyzer(success, permutation_keys(2, 300, 12), options, torch.device("cpu"), humans=7, seed=1, channels=1)
    analyzer.process(d, slice(0, 1))
    out = analyzer.finish()
    assert abs(out["rel_div_null_mean"][0]) < 0.05 and out["rel_div_null_std"][0] > 0
    assert 0.0 < out["rel_div_p_perm"][0] <= 1.0
