from pathlib import Path

import pytest
import torch

from open_badger.training.supervision_weights import SupervisionWeighting, phase_ratios
from open_badger.training.training import load_training_config

REPO = Path(__file__).resolve().parents[2]
JOB = REPO / "configs/training/train_vjepa_state_value_critic_divergence_weighted.yaml"
UNIFORM_JOB = REPO / "configs/training/train_vjepa_state_value_critic_uniform.yaml"
TASKS = ["A", "B", "C"]


def config(**changes):
    return {"profile": "onset_ramp", "min_weight": 0.25, "ramp_frames": 32, "onsets": {"A": 208, "B": None, "C": 32}, **changes}


def weights(weighting, task, frames):
    ids = torch.full((len(frames),), TASKS.index(task))
    return weighting.weights(ids, torch.tensor(frames)).tolist()


def test_weight_ramps_linearly_across_a_window_centred_on_the_onset():
    weighting = SupervisionWeighting.from_config(config(), TASKS)
    frames = [0, 176, 192, 200, 208, 216, 224, 240, 1040]
    assert weights(weighting, "A", frames) == pytest.approx([0.25, 0.25, 0.25, 0.4375, 0.625, 0.8125, 1.0, 1.0, 1.0])
    assert weights(weighting, "C", [0, 16, 32, 48, 64]) == pytest.approx([0.25, 0.25, 0.625, 1.0, 1.0])


def test_tasks_without_an_onset_and_the_uniform_profile_have_weight_one():
    weighting = SupervisionWeighting.from_config(config(), TASKS)
    assert weights(weighting, "B", [0, 208, 500]) == [1.0, 1.0, 1.0]
    uniform = SupervisionWeighting.from_config({"profile": "uniform"}, TASKS)
    assert weights(uniform, "A", [0, 300]) == [1.0, 1.0]


def test_normalizer_is_the_mean_weight_over_the_training_anchors():
    weighting = SupervisionWeighting.from_config(config(), TASKS)
    ids = torch.tensor([0, 0, 0, 1, 2, 2])
    frames = torch.tensor([0, 208, 240, 100, 0, 64])
    expected = (0.25 + 0.625 + 1.0 + 1.0 + 0.25 + 1.0) / 6
    assert weighting.fixed_mean(ids, frames) == pytest.approx(expected)
    unnormalized = SupervisionWeighting.from_config(config(normalization="none"), TASKS)
    assert unnormalized.fixed_mean(ids, frames) == 1.0


def test_config_must_list_every_task_and_use_valid_values():
    assert SupervisionWeighting.from_config(None, TASKS) is None
    for bad, message in (
        (config(onsets={"A": 1, "B": None}), "missing"),
        (config(onsets={"A": 1, "B": None, "C": None, "D": 3}), "unknown"),
        (config(onsets={"A": -1, "B": None, "C": None}), "non-negative"),
        (config(min_weight=0.0), "min_weight"),
        (config(ramp_frames=0), "ramp_frames"),
        (config(profile="mystery"), "profile"),
        (config(normalization="batch_mean"), "normalization"),
    ):
        with pytest.raises(ValueError, match=message):
            SupervisionWeighting.from_config(bad, TASKS)


def test_summary_reports_each_task_and_the_normalizer():
    weighting = SupervisionWeighting.from_config(config(), TASKS)
    ids, frames = torch.tensor([0, 1, 2]), torch.tensor([0, 0, 0])
    text = "\n".join(weighting.summary(ids, frames, weighting.fixed_mean(ids, frames)))
    assert "normalizer" in text and text.count("\n") == 4


def test_divergence_weighted_job_matches_the_specification():
    model_config, data_config = load_training_config(JOB)
    assert model_config["model"]["name"] == "vjepa_predictive_q_critic"
    assert model_config["input"]["use_actions"] is False
    assert data_config["source_filter"] is None
    value = model_config["value"]
    assert (value["failure_penalty"], value["max_episode_length"], value["num_bins"]) == (1050.0, 1050, 201)
    assert model_config["training"]["epochs"] == 5 and model_config["predictive"]["loss_weight"] == 10.0
    assert model_config["training"]["gradient_accumulation_steps"] == 2 and data_config["loader"]["batch_size"] == 64
    assert data_config["validation"]["group_by"] == "task_source"
    weighting = SupervisionWeighting.from_config(model_config["supervision_weighting"], model_config["input"]["task_names"])
    assert (weighting.min_weight, weighting.ramp_frames, weighting.normalization) == (0.25, 32.0, "global_mean")
    assert {t: o for t, o in weighting.onsets.items() if o is not None} == {
        "CloseBlenderLid": 208, "CoffeeSetupMug": 128, "OpenCabinet": 144, "OpenDrawer": 224, "PickPlaceCounterToCabinet": 32,
        "PickPlaceCounterToStove": 128, "PickPlaceSinkToCounter": 160, "PickPlaceToasterToCounter": 112, "TurnOffStove": 208,
        "TurnOnElectricKettle": 80,
    }
    assert weighting.onsets["PickPlaceDrawerToCounter"] is None


def test_phases_split_each_task_at_the_ramp_window_and_skip_tasks_without_an_onset():
    weighting = SupervisionWeighting.from_config(config(), TASKS)
    frames = torch.tensor([0, 176, 192, 208, 224, 240, 100, 0])
    ids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 2])
    # A (onset 208, window [192, 224]): pre below 192, transition 192..224, post above 224. B has no onset. C (onset 32): frame 0 is pre.
    assert weighting.phases(ids, frames).tolist() == [0, 0, 1, 1, 1, 2, -1, 0]
    assert SupervisionWeighting.from_config({"profile": "uniform"}, TASKS).phases(ids, frames).tolist() == [-1] * 8


def test_phase_ratios_pool_numerators_into_means_over_each_phase():
    # Two groups: 4 anchors (1 pre, 3 post) and 4 anchors (4 post); errors sum to 8 and 20 over their post anchors.
    metrics = {
        "val/a/phase_pre_frac": 0.25, "val/a/phase_pre_cross_entropy_num": 0.25 * 2.0,
        "val/a/phase_pre_expected_return_mae_num": 0.25 * 10.0, "val/a/phase_pre_expected_abs_bin_error_num": 0.25 * 1.0,
        "val/a/phase_post_frac": 0.75, "val/a/phase_post_cross_entropy_num": 8 / 4,
        "val/a/phase_post_expected_return_mae_num": 0.0, "val/a/phase_post_expected_abs_bin_error_num": 8 / 4,
        "val/b/phase_post_frac": 1.0, "val/b/phase_post_cross_entropy_num": 20 / 4,
        "val/b/phase_post_expected_return_mae_num": 0.0, "val/b/phase_post_expected_abs_bin_error_num": 20 / 4,
        "val/b/phase_pre_frac": 0.0, "val/b/phase_pre_cross_entropy_num": 0.0,
        "val/b/phase_pre_expected_return_mae_num": 0.0, "val/b/phase_pre_expected_abs_bin_error_num": 0.0,
        "val/loss": 1.0,
    }
    out = phase_ratios(metrics)
    assert out["val/a/post_expected_abs_bin_error"] == pytest.approx(2.0 / 0.75)
    assert out["val/a/pre_cross_entropy"] == pytest.approx(2.0) and out["val/a/post_fraction"] == 0.75
    assert "val/b/pre_cross_entropy" not in out and out["val/b/post_expected_abs_bin_error"] == pytest.approx(5.0)
    assert not [k for k in out if "phase_" in k] and out["val/loss"] == 1.0


def test_uniform_profile_with_onsets_defines_phases_but_does_not_weight():
    weighting = SupervisionWeighting.from_config({"profile": "uniform", "ramp_frames": 32, "onsets": {"A": 208, "B": None, "C": 32}}, TASKS)
    assert not weighting.weighted and SupervisionWeighting.from_config(config(), TASKS).weighted
    assert weights(weighting, "A", [0, 208, 300]) == [1.0, 1.0, 1.0]
    frames, ids = torch.tensor([0, 176, 192, 208, 224, 240, 100, 0]), torch.tensor([0, 0, 0, 0, 0, 0, 1, 2])
    assert weighting.phases(ids, frames).tolist() == [0, 0, 1, 1, 1, 2, -1, 0]
    assert weighting.fixed_mean(ids, frames) == 1.0
    with pytest.raises(ValueError, match="must list every task"):
        SupervisionWeighting.from_config({"profile": "uniform", "onsets": {"A": 1}}, TASKS)


def test_uniform_job_differs_from_the_weighted_job_only_in_the_loss_weighting_and_snapshots():
    uniform, uniform_data = load_training_config(UNIFORM_JOB)
    weighted, weighted_data = load_training_config(JOB)
    assert uniform_data == weighted_data and uniform_data["source_filter"] is None
    for section in ("finetuning", "predictive", "value", "input", "runtime", "model"):
        assert uniform[section] == weighted[section], section
    shared = {k: v for k, v in uniform["training"].items() if k != "checkpointing"}
    assert shared == {k: v for k, v in weighted["training"].items() if k != "checkpointing"}
    names = uniform["input"]["task_names"]
    a, b = (SupervisionWeighting.from_config(c["supervision_weighting"], names) for c in (uniform, weighted))
    assert not a.weighted and b.weighted and a.onsets == b.onsets and a.ramp_frames == b.ramp_frames
    assert uniform["input"]["use_actions"] is False and uniform["predictive"]["loss_weight"] == 10.0
    assert uniform["value"]["failure_penalty"] == 1050.0 and uniform["value"]["num_bins"] == 201
    checkpointing = uniform["training"]["checkpointing"]
    assert checkpointing["best_metric"] == "val/expected_return_mae"
    assert checkpointing["extra_best_metrics"] == {
        "best_autonomous": "val_autonomous/expected_return_mae", "best_post_divergence": "val_autonomous/post_expected_return_mae"}
