import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from open_badger.analysis import action_stats as stats
from open_badger.analysis import actions as act
from open_badger.analysis.channels import auroc_scores, bootstrap_weights, permutation_keys
from scripts import analyze_action_divergence as script


def unit_scales():
    return {f"dim/{act.DIM_NAMES[k]}": 1.0 for k in act.ACTIVE_DIMS}


def test_layout_matches_the_dimensions_and_groups():
    assert [row["name"] for row in act.LAYOUT] == list(act.DIM_NAMES)
    assert sorted(k for dims in act.GROUP_DIMS.values() for k in dims) == [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    assert act.CONSTANT_DIMS == (3,) and 3 not in act.ACTIVE_DIMS


def test_windows_are_anchored_and_never_padded():
    assert act.window_bounds("inst", 32, 16) == (32, 32)
    assert act.window_bounds("hist", 32, 16) == (17, 32)
    assert act.window_bounds("prev", 32, 16) == (16, 31)
    assert act.window_bounds("fwd", 32, 16) == (32, 47)
    assert not act.window_valid("hist", 0, 100, 16) and act.window_valid("hist", 15, 100, 16)
    assert not act.window_valid("prev", 15, 100, 16) and act.window_valid("prev", 16, 100, 16)
    assert act.window_valid("fwd", 84, 100, 16) and not act.window_valid("fwd", 85, 100, 16)
    actions = {7: np.arange(40 * 12, dtype=float).reshape(40, 12), 8: np.zeros((20, 12))}
    w, valid = act.window_array(actions, [7, 8], [40, 20], [0, 1], 8, "fwd", 16)
    assert valid.tolist() == [True, False] and np.isnan(w[1]).all()
    assert np.array_equal(w[0], actions[7][8:24])


def brute_force_components(w, scales):
    n, h, _ = w.shape
    out = {}
    for i in range(n):
        for j in range(n):
            diff = np.abs(w[i] - w[j])
            out.setdefault("vector", np.zeros((n, n)))[i, j] = np.mean([diff[:, k].mean() / scales[f"dim/{act.DIM_NAMES[k]}"] for k in act.ACTIVE_DIMS])
            out.setdefault("eef_position", np.zeros((n, n)))[i, j] = np.sqrt((diff[:, 5:8] ** 2).sum(-1)).mean()
            out.setdefault("gripper", np.zeros((n, n)))[i, j] = diff[:, 11].mean()
            out.setdefault("step3", np.zeros((n, n)))[i, j] = np.mean([diff[3, k] / scales[f"dim/{act.DIM_NAMES[k]}"] for k in act.ACTIVE_DIMS])
    return out


def test_window_components_match_a_brute_force_computation():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(5, 4, 12))
    w[..., 3] = 0.0
    scales = {f"dim/{act.DIM_NAMES[k]}": 0.5 + 0.1 * k for k in act.ACTIVE_DIMS}
    comps = act.window_components(torch.as_tensor(w), scales, steps=True, cells=True)
    expected = brute_force_components(w, scales)
    np.testing.assert_allclose(comps["vector"].numpy(), expected["vector"], atol=1e-12)
    np.testing.assert_allclose(comps["group/eef_position"].numpy(), expected["eef_position"], atol=1e-12)
    np.testing.assert_allclose(comps["group/gripper"].numpy(), expected["gripper"], atol=1e-12)
    np.testing.assert_allclose(comps["step/03"].numpy(), expected["step3"], atol=1e-12)
    np.testing.assert_allclose(comps["cell/02/eef_dx"].numpy(), np.abs(w[:, None, 2, 5] - w[None, :, 2, 5]), atol=1e-12)
    assert torch.equal(comps["vector"], comps["vector"].T) and float(comps["vector"].diagonal().abs().max()) == 0.0
    assert set(act.summary_names(4)) <= set(comps) and len(act.cell_names(4)) == 4 * len(act.ACTIVE_DIMS)


def test_dynamic_inputs_are_undefined_before_the_interval_and_cumulative_forward_needs_a_full_window():
    actions = {1: np.arange(100 * 12, dtype=float).reshape(100, 12), 2: np.ones((30, 12))}
    inputs = act.dynamic_inputs(actions, [1, 2], [100, 30], [0, 1], 20, [4, 32], 16)
    assert set(inputs) == {"da4", "cum4"}
    np.testing.assert_allclose(inputs["da4"][0], actions[1][20] - actions[1][16])
    np.testing.assert_allclose(inputs["cum4"][0], actions[1][16:20].sum(0))
    forward = act.dynamic_inputs(actions, [1, 2], [100, 30], [0, 1], 20, [4], 16, forward=True)["cumfwd"]
    np.testing.assert_allclose(forward[0], actions[1][20:36].sum(0))
    assert np.isnan(forward[1]).all()


def test_floored_scales_lift_quiet_base_components_to_the_quietest_arm_component():
    raw = {f"dim/{n}": v for n, v in zip(act.DIM_NAMES, [0.006, 0.006, 0.006, 0.0, 0.0, 0.3, 0.2, 0.2, 0.05, 0.07, 0.06, 0.6], strict=True)}
    raw.update({"da4/base_motion": 0.01, "da4/control_mode": 0.0, "da4/eef_position": 0.3, "da4/eef_rotation": 0.1, "da4/gripper": 0.5})
    floored = script.floored_scales(raw)
    assert floored["dim/base_forward"] == pytest.approx(0.05) and floored["dim/control_mode"] == pytest.approx(0.05)
    assert floored["dim/eef_dx"] == 0.3 and floored["dim/eef_drx"] == 0.05
    assert floored["da4/control_mode"] == pytest.approx(0.1) and floored["da4/eef_position"] == 0.3


def test_weight_grid_covers_the_simplex_and_equal_weights():
    grid = stats.weight_grid(0.25)
    assert len(grid) == 16 and all(sum(w) == pytest.approx(1.0) and min(w) >= 0 for w in grid)
    assert (0.5, 0.5, 0.0) in grid and (1 / 3, 1 / 3, 1 / 3) in grid and (0.0, 0.0, 1.0) in grid
    assert len({stats.weight_name(w) for w in grid}) == 16


def test_combine_divides_each_modality_by_its_mean_pair_distance():
    rng = np.random.default_rng(1)
    a, b = rng.random((6, 6)), 10 * rng.random((6, 6))
    a, b = a + a.T, b + b.T
    np.fill_diagonal(a, 0), np.fill_diagonal(b, 0)
    mixed = stats.combine([a, b], [0.25, 0.75])
    np.testing.assert_allclose(mixed, 0.25 * a / stats.mean_pair_distance(a) + 0.75 * b / stats.mean_pair_distance(b))
    np.testing.assert_allclose(stats.combine([a, b], [1.0, 0.0]), a / stats.mean_pair_distance(a))


def test_weighted_auroc_with_integer_weights_matches_replicated_scores():
    rng = np.random.default_rng(2)
    score = torch.as_tensor(rng.normal(size=(1, 1, 12)))
    success = torch.as_tensor(rng.random(12) < 0.5)
    counts = torch.as_tensor(rng.integers(1, 4, size=12), dtype=torch.float64)
    weighted = stats.weighted_auroc(score, ((~success) * counts)[None, None], (success * counts)[None, None])
    repeated = torch.repeat_interleave(score[0, 0], counts.long())
    labels = torch.repeat_interleave(success, counts.long())
    expected = auroc_scores(repeated[None, None], (~labels)[None, None], labels[None, None])
    assert float(weighted[0, 0]) == pytest.approx(float(expected[0, 0]))


def separable_channels(n=40, seed=0):
    rng = np.random.default_rng(seed)
    success = np.arange(n) < n // 2
    x = rng.normal(size=(n, 3))
    signal = x.copy()
    signal[~success] += 2.0
    noise = rng.normal(size=(n, 3))
    d = lambda p: torch.cdist(torch.as_tensor(p), torch.as_tensor(p))
    return success, torch.stack([d(noise), d(signal)])


def test_paired_deltas_are_zero_for_the_baseline_and_positive_for_an_informative_channel():
    success, d = separable_channels()
    keys = permutation_keys(0, 200, len(success))
    out = stats.paired_deltas(d, success, keys, 0, bootstrap=100, permutations=200, ci_level=0.95, seed=1)
    assert out["delta_auroc"][0] == 0.0 and out["delta_auroc"][1] > 0.2
    assert out["delta_auroc_ci_lo"][1] > 0 and out["delta_auroc_boot_p"][1] < 0.05 and out["delta_auroc_p_perm"][1] < 0.05
    assert out["delta_rel_div"][1] > 0


def test_nearest_neighbors_exclude_self_and_respect_allowed_pairs():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(12, 2))
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    q, n = stats.nearest_neighbors(d, 3)
    assert len(q) == 36 and (q != n).all()
    allowed = np.arange(12)[:, None] // 4 == np.arange(12)[None, :] // 4
    q2, n2 = stats.nearest_neighbors(d, 5, allowed)
    assert (q2 // 4 == n2 // 4).all() and len(q2) == 12 * 3


def pair_data(n=60, seed=0, confound=False):
    rng = np.random.default_rng(seed)
    success = np.arange(n) % 2 == 0
    base = rng.random((n, n))
    base = (base + base.T) / 2
    if confound:
        base = base + 0.5 * (success[:, None] != success[None, :])
    np.fill_diagonal(base, 0)
    action = base.copy() if confound else rng.random((n, n))
    action = (action + action.T) / 2
    np.fill_diagonal(action, 0)
    return success, base, action


def gap(success, base, action, k=20, permutations=300):
    keys = permutation_keys(0, permutations, len(success))
    # neighbours by a label-free random score so same and opposite pairs are present
    rng = np.random.default_rng(5)
    score = rng.random(base.shape)
    score = (score + score.T) / 2
    q, nb = stats.nearest_neighbors(score, k)
    return stats.conditional_statistics(action, base, q, nb, success, keys, n_bins=5, bootstrap=100, permutations=permutations, ci_level=0.95, seed=2)


def test_conditional_gap_vanishes_when_action_depends_only_on_the_base_distance():
    success, base, action = pair_data(confound=True)
    out = gap(success, base, action)
    alike = (success[:, None] == success[None, :]) & ~np.eye(60, dtype=bool)
    raw_gap = action[success[:, None] != success[None, :]].mean() - action[alike].mean()
    assert raw_gap > 0.4
    assert abs(float(out["gap"])) < 0.15 * raw_gap
    assert float(out["base_gap"]) == pytest.approx(0.0, abs=0.1)


def test_conditional_gap_detects_an_action_signal_at_equal_base_distance():
    success, base, action = pair_data(seed=1)
    opposite = success[:, None] != success[None, :]
    action = action + 0.6 * opposite
    out = gap(success, base, action)
    assert float(out["gap"]) > 0.4 and float(out["gap_p_perm"]) < 0.05 and float(out["gap_ci_lo"]) > 0
    assert float(out["base_gap"]) == pytest.approx(0.0, abs=0.1)


def test_local_gain_reranking_by_an_informative_action_improves_auroc():
    n = 80
    rng = np.random.default_rng(4)
    success = np.arange(n) % 2 == 0
    base = rng.random((n, n))
    base = (base + base.T) / 2
    action = rng.random((n, n)) + 1.0 * (success[:, None] != success[None, :])
    action = (action + action.T) / 2
    out = stats.local_gain(base, action, 20, 3, success, permutation_keys(0, 200, n), bootstrap=100, permutations=200, ci_level=0.95, seed=1)
    assert out["delta_auroc"][0] > 0.1 and out["delta_auroc_ci_lo"][0] > 0 and out["delta_auroc_p_perm"][0] < 0.05


def test_load_episode_actions_checks_shape_and_constant_torso(tmp_path):
    root = tmp_path / "ds"
    (root / "data").mkdir(parents=True)

    def write(torso):
        rows = [[float(f + k) for k in range(12)] for f in range(5)]
        for r in rows:
            r[3] = torso
        table = pa.table({"episode_index": [3] * 5, "frame_index": list(range(5)), "action": pa.array(rows, type=pa.list_(pa.float64()))})
        pq.write_table(table, root / "data" / "f.parquet")

    write(0.0)
    assert act.load_episode_actions(root, [3])[3].shape == (5, 12)
    write(0.5)
    with pytest.raises(ValueError, match="torso"):
        act.load_episode_actions(root, [3])


def test_bootstrap_resamples_are_shared_across_channels():
    success = np.arange(10) < 5
    a, b = bootstrap_weights(success, 5, 3), bootstrap_weights(success, 5, 3)
    assert torch.equal(a.ws, b.ws) and torch.equal(a.wf, b.wf)
