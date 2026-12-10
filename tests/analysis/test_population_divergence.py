import numpy as np
import pytest
import torch

from open_badger.analysis.channels import (
    AnalysisOptions,
    permutation_keys,
    task_half_assignment,
)
from open_badger.analysis.populations import (
    GROUPS,
    build_population_plans,
    classify_episode,
    speed_summary,
)
from open_badger.analysis.reference import ReferenceAnalyzer, human_pair_statistics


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
