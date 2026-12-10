import json
from pathlib import Path

import pytest
import torch
from synthetic_lerobot import SYNTHETIC_EPISODE_LENGTHS

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    ReturnConfig,
    ReturnLabeledDataset,
    classes_to_returns,
    episode_returns,
    load_episode_outcomes,
    open_lerobot_dataset,
    returns_to_classes,
)
from open_badger.training.training import build_training_dataloader
from scripts import prepare_outcomes
from scripts import train as train_script

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_ROOT = REPO_ROOT / "datasets/molmoact2-droid-put-everything-in-box"
CONFIG = ReturnConfig(num_bins=201, step_penalty=1.0, failure_penalty=600.0, max_episode_length=1200)
VALUE_CONFIG = {"num_bins": 201, "step_penalty": 1.0, "failure_penalty": 600.0,
                "max_episode_length": 1200}


def test_success_episode_returns_count_down_to_zero():
    assert episode_returns(4, True, CONFIG).tolist() == [-3.0, -2.0, -1.0, 0.0]


def test_failed_episode_returns_include_the_terminal_failure_penalty():
    assert episode_returns(3, False, CONFIG).tolist() == [-602.0, -601.0, -600.0]


def test_returns_to_classes_uses_a_uniform_grid_with_class_zero_best():
    assert CONFIG.min_return == -1800.0
    returns = torch.tensor([0.0, -9.0, -900.0, -1800.0, -5000.0, 5.0])

    assert returns_to_classes(returns, CONFIG).tolist() == [0, 1, 100, 200, 200, 0]


def test_class_grid_points_round_trip_and_error_is_half_a_bin():
    classes = torch.arange(CONFIG.num_bins)
    assert torch.equal(returns_to_classes(classes_to_returns(classes, CONFIG), CONFIG), classes)
    returns = torch.linspace(CONFIG.min_return, 0.0, 5000)
    error = (classes_to_returns(returns_to_classes(returns, CONFIG), CONFIG) - returns).abs()
    assert error.max().item() <= abs(CONFIG.min_return) / (CONFIG.num_bins - 1) / 2 + 1e-3


def test_every_frame_of_the_real_horizon_lands_in_range():
    for success in (True, False):
        classes = returns_to_classes(episode_returns(1200, success, CONFIG), CONFIG)
        assert classes.min() >= 0 and classes.max() <= 200
        assert classes[-1].item() == (0 if success else 67)  # round(600 / 1800 * 200)
    assert classes[0].item() == 200


def test_return_config_validation_and_longest_episode_fallback():
    with pytest.raises(ValueError, match="num_bins"):
        ReturnConfig(num_bins=1)
    with pytest.raises(ValueError, match="failure_penalty"):
        ReturnConfig(failure_penalty=-1.0)
    config = ReturnConfig.from_mapping({"max_episode_length": None}, longest_episode=7)
    assert config.max_episode_length == 7 and config.failure_penalty == 600.0


def write_outcomes(path, outcomes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"episodes": {str(k): {"success": v} for k, v in outcomes.items()}}))


def test_load_episode_outcomes_validates_format(tmp_path):
    write_outcomes(tmp_path / "o.json", {0: True, 1: False})
    assert load_episode_outcomes(tmp_path / "o.json") == {0: True, 1: False}
    (tmp_path / "bad.json").write_text(json.dumps({"episodes": {"0": {"success": "yes"}}}))
    with pytest.raises(ValueError, match="boolean"):
        load_episode_outcomes(tmp_path / "bad.json")
    with pytest.raises(FileNotFoundError, match="prepare_outcomes"):
        load_episode_outcomes(tmp_path / "missing.json")


OUTCOMES = {0: True, 1: False, 2: False}


def expected_label(episode, frame, config=CONFIG):
    returns = episode_returns(SYNTHETIC_EPISODE_LENGTHS[episode], OUTCOMES[episode], config)
    return returns[frame].item(), returns_to_classes(returns[frame], config).item()


def test_labels_stay_aligned_under_episode_selection_shuffling_and_workers(synthetic_data_config):
    config = synthetic_data_config(action_horizon=0)
    config["source"]["episodes"] = [2, 0]
    dataset = ReturnLabeledDataset(open_lerobot_dataset(config), OUTCOMES, VALUE_CONFIG)
    loader = build_training_dataloader(
        dataset, {"loader": {"batch_size": 3, "num_workers": 2}}, seed=11
    )

    seen = []
    for batch in loader:
        # No action window: LeRobot returns only the current frame's action, unpadded.
        assert batch["action"].ndim == 2 and "action_is_pad" not in batch
        for episode, frame, success, value, label in zip(
            batch["episode_index"].tolist(),
            batch["frame_index"].tolist(),
            batch["success"].tolist(),
            batch["return"].tolist(),
            batch["return_class"].tolist(),
            strict=True,
        ):
            assert success is OUTCOMES[episode]
            assert (value, label) == expected_label(episode, frame)
            seen.append((episode, frame))
    assert sorted(seen) == [(e, f) for e in (0, 2) for f in range(SYNTHETIC_EPISODE_LENGTHS[e])]


def test_wrapper_requires_outcomes_and_a_big_enough_return_range(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0))
    with pytest.raises(ValueError, match="No success/failure outcome"):
        ReturnLabeledDataset(dataset, {0: True}, VALUE_CONFIG)
    with pytest.raises(ValueError, match="longer than value.max_episode_length"):
        ReturnLabeledDataset(dataset, OUTCOMES, {**VALUE_CONFIG, "max_episode_length": 5})
    resolved = ReturnLabeledDataset(dataset, OUTCOMES, {**VALUE_CONFIG, "max_episode_length": None})
    assert resolved.config.max_episode_length == max(SYNTHETIC_EPISODE_LENGTHS)


def test_prepare_outcomes_writes_the_episode_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"total_episodes": 2}))
    (tmp_path / "results.json").write_text(json.dumps({"tasks": {"env": {"episodes": [
        {"episode": 0, "success": True}, {"episode": 1, "success": False}]}}}))
    monkeypatch.setattr("sys.argv", ["prepare_outcomes.py", "--data-root", str(tmp_path)])

    prepare_outcomes.main()

    assert load_episode_outcomes(tmp_path / OUTCOMES_RELATIVE_PATH) == {0: True, 1: False}
    assert "1/2 successful" in capsys.readouterr().out


def test_prepare_outcomes_rejects_mismatched_episode_counts(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"total_episodes": 3}))
    (tmp_path / "results.json").write_text(json.dumps({"tasks": {"env": {"episodes": [
        {"episode": 0, "success": True}]}}}))
    monkeypatch.setattr("sys.argv", ["prepare_outcomes.py", "--data-root", str(tmp_path)])

    with pytest.raises(SystemExit):
        prepare_outcomes.main()


def test_critic_job_config_builds_labeled_dataset_through_train_script(
    tmp_path, synthetic_lerobot_root
):
    write_outcomes(synthetic_lerobot_root / OUTCOMES_RELATIVE_PATH, OUTCOMES)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(json.dumps({
        "source": {"backend": "local", "dataset_id": "test/synthetic",
                   "root": str(synthetic_lerobot_root)},
        "features": {"image_keys": []},
        "sampling": {"action_horizon": 0},
        "loader": {"batch_size": 2, "num_workers": 0},
    }))
    job_yaml = tmp_path / "job.yaml"
    job_yaml.write_text(json.dumps({
        "model": {"config": str(REPO_ROOT / "configs/models/vla/qwen3.5-2b.yaml"),
                  "strategy": "head_only"},
        "data": {"config": str(data_yaml)},
    }))
    args = train_script._build_parser().parse_args(["--config", str(job_yaml), "--episodes", "1"])

    model_config, _, dataset, metadata, validation_sets = train_script._prepare_training_data(args)
    assert validation_sets == {}

    assert isinstance(dataset, ReturnLabeledDataset)
    assert model_config["model"]["name"] == "recap_critic"
    assert model_config["finetuning"]["selected_strategy"] == "head_only"
    assert len(dataset) == metadata.total_frames == SYNTHETIC_EPISODE_LENGTHS[1]
    shipped = ReturnConfig.from_mapping(model_config["value"])
    assert dataset.config == shipped
    assert dataset[0]["return_class"].item() == expected_label(1, 0, shipped)[1]


def test_shipped_critic_configs_compose():
    from open_badger.training.training import load_training_config

    model_config, data_config = load_training_config(
        REPO_ROOT / "configs/training/train_value_critic.yaml"
    )

    value = model_config["value"]
    assert (value["num_bins"], value["failure_penalty"], value["max_episode_length"]) == (
        201, 1200.0, 1200,
    )
    # Every failure frame is worse than every possible success frame.
    assert -value["failure_penalty"] <= -(value["max_episode_length"] - 1)
    assert data_config["sampling"]["action_horizon"] == 10
    assert model_config["input"]["use_actions"] is True and model_config["input"]["use_state"] is True
    assert len(data_config["features"]["image_keys"]) == 3
    strategies = model_config["finetuning"]["strategies"]
    assert model_config["finetuning"]["selected_strategy"] == "lora"
    assert [strategies[n]["train_mode"] for n in ("lora", "full_finetune", "head_only")] == [
        "lora", "full", "head",
    ]
    assert data_config["loader"]["batch_size"] == 32


@pytest.mark.skipif(not (REAL_ROOT / "meta/episode_outcomes.json").is_file(),
                    reason="DROID dataset or its outcomes file is not present.")
def test_real_dataset_outcomes_match_episode_lengths_and_label_ranges():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from open_badger.data.returns import selected_episode_lengths

    dataset = LeRobotDataset("local", root=REAL_ROOT)
    spans = selected_episode_lengths(dataset)
    results = json.loads((REAL_ROOT / "results.json").read_text())["tasks"]
    episodes = next(iter(results.values()))["episodes"]
    outcomes = load_episode_outcomes(REAL_ROOT / OUTCOMES_RELATIVE_PATH)

    assert {e["episode"]: e["steps"] for e in episodes} == {e: n for e, (_, n) in spans.items()}
    assert outcomes == {e["episode"]: e["success"] for e in episodes}
    labeled = ReturnLabeledDataset(dataset, outcomes, VALUE_CONFIG)
    assert labeled._classes.min() >= 0 and labeled._classes.max() <= 200
    last_success = next(e for e, ok in outcomes.items() if ok)
    start, length = spans[last_success]
    assert labeled._classes[start + length - 1].item() == 0


def test_stratified_split_holds_out_whole_episodes_of_each_outcome():
    from open_badger.data import split_validation_episodes

    outcomes = {e: e < 10 for e in range(40)}  # 10 successes, 30 failures
    split = split_validation_episodes(outcomes, range(40), num_success=2, num_failure=3, seed=7)
    again = split_validation_episodes(outcomes, range(40), num_success=2, num_failure=3, seed=7)
    other = split_validation_episodes(outcomes, range(40), num_success=2, num_failure=3, seed=8)

    train, val_success, val_failure = split
    assert split == again and split != other
    assert len(train) == 35 and len(val_success) == 2 and len(val_failure) == 3
    assert all(outcomes[e] for e in val_success) and not any(outcomes[e] for e in val_failure)
    assert set(train).isdisjoint(val_success + val_failure)
    assert sorted(train + val_success + val_failure) == list(range(40))


def test_stratified_split_rejects_impossible_requests():
    from open_badger.data import split_validation_episodes

    outcomes = {0: True, 1: False, 2: False}
    with pytest.raises(ValueError, match="Cannot hold out"):
        split_validation_episodes(outcomes, range(3), num_success=2, num_failure=0, seed=0)
    with pytest.raises(ValueError, match="no training episodes"):
        split_validation_episodes(outcomes, range(3), num_success=1, num_failure=2, seed=0)
    with pytest.raises(ValueError, match="No success/failure outcome"):
        split_validation_episodes({0: True}, range(3), num_success=0, num_failure=0, seed=0)


def prepare_with_validation(tmp_path, synthetic_lerobot_root, validation, episodes=None):
    write_outcomes(synthetic_lerobot_root / OUTCOMES_RELATIVE_PATH, OUTCOMES)
    data = {
        "source": {"backend": "local", "dataset_id": "test/synthetic",
                   "root": str(synthetic_lerobot_root), "episodes": episodes},
        "features": {"image_keys": []},
        "sampling": {"action_horizon": 0},
        "loader": {"batch_size": 2, "num_workers": 0},
        "validation": validation,
    }
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(json.dumps(data))
    job_yaml = tmp_path / "job.yaml"
    job_yaml.write_text(json.dumps({
        "model": {"config": str(REPO_ROOT / "configs/models/vla/qwen3.5-2b.yaml")},
        "data": {"config": str(data_yaml)},
    }))
    args = train_script._build_parser().parse_args(["--config", str(job_yaml)])
    return train_script._prepare_training_data(args)


def test_validation_split_removes_held_out_episodes_from_training(tmp_path, synthetic_lerobot_root):
    _, data_config, train_set, metadata, validation_sets = prepare_with_validation(
        tmp_path, synthetic_lerobot_root,
        {"num_success": 1, "num_failure": 1, "seed": 3, "frame_stride": 2},
    )

    resolved = data_config["validation"]["resolved_episodes"]
    held_failure = resolved["failure"][0]
    assert set(validation_sets) == {"success", "failure"} and resolved["success"] == [0]
    assert held_failure in (1, 2)
    # Training keeps only the one remaining episode, and records it in the config.
    train_episode = next(e for e in (1, 2) if e != held_failure)
    assert data_config["source"]["episodes"] == [train_episode]
    assert metadata.total_episodes == 1 and len(train_set) == SYNTHETIC_EPISODE_LENGTHS[train_episode]
    assert {train_set[i]["episode_index"].item() for i in range(len(train_set))} == {train_episode}
    # Validation frames come only from the held-out episodes and respect the frame stride.
    for group, episode in (("success", 0), ("failure", held_failure)):
        group_set = validation_sets[group]
        assert {group_set[i]["episode_index"].item() for i in range(len(group_set))} == {episode}
        assert len(group_set) == -(-SYNTHETIC_EPISODE_LENGTHS[episode] // 2)


def test_validation_uses_one_bin_grid_for_train_and_validation(tmp_path, synthetic_lerobot_root):
    *_, train_set, _, validation_sets = prepare_with_validation(
        tmp_path, synthetic_lerobot_root, {"num_success": 1, "num_failure": 0, "seed": 0}
    )

    assert train_set.config == validation_sets["success"].dataset.config


def test_validation_is_off_when_counts_are_zero(tmp_path, synthetic_lerobot_root):
    *_, validation_sets = prepare_with_validation(
        tmp_path, synthetic_lerobot_root, {"num_success": 0, "num_failure": 0}
    )

    assert validation_sets == {}


def test_explicit_validation_episodes_override_the_counts(tmp_path, synthetic_lerobot_root):
    validation_sets = prepare_with_validation(
        tmp_path, synthetic_lerobot_root, {"episodes": [2], "num_success": 5}
    )[-1]

    assert set(validation_sets) == {"failure"}


def test_validation_cannot_consume_every_episode(tmp_path, synthetic_lerobot_root):
    with pytest.raises(ValueError, match="no training episodes"):
        prepare_with_validation(tmp_path, synthetic_lerobot_root, {"episodes": [0, 1, 2]})


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"episodes": {str(k): v for k, v in records.items()}}))


def test_successful_episodes_end_at_their_terminal_frame(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0))
    labeled = ReturnLabeledDataset(dataset, OUTCOMES, VALUE_CONFIG, terminal_frames={0: 2, 1: None, 2: 1})

    items = [labeled[i] for i in range(len(labeled))]
    by_episode = {e: [x for x in items if x["episode_index"].item() == e] for e in (0, 1, 2)}

    # Episode 0 succeeded at frame 2: three frames counting down to zero.
    assert [x["frame_index"].item() for x in by_episode[0]] == [0, 1, 2]
    assert [x["return"].item() for x in by_episode[0]] == [-2.0, -1.0, 0.0]
    assert [x["return_class"].item() for x in by_episode[0]] == [
        returns_to_classes(-t, labeled.config).item() for t in (2.0, 1.0, 0.0)
    ]
    # Failed episodes ignore terminal frames and keep every frame, with the failure penalty.
    assert len(by_episode[2]) == SYNTHETIC_EPISODE_LENGTHS[2]
    assert by_episode[1][0]["return"].item() == -(SYNTHETIC_EPISODE_LENGTHS[1] - 1) - 600.0
    assert len(labeled) == 3 + SYNTHETIC_EPISODE_LENGTHS[1] + SYNTHETIC_EPISODE_LENGTHS[2]


def test_terminal_truncation_keeps_labels_aligned_under_episode_selection(synthetic_data_config):
    config = synthetic_data_config(action_horizon=0)
    config["source"]["episodes"] = [2, 0]
    labeled = ReturnLabeledDataset(
        open_lerobot_dataset(config), OUTCOMES, VALUE_CONFIG, terminal_frames={0: 2}
    )

    seen = [(labeled[i]["episode_index"].item(), labeled[i]["frame_index"].item()) for i in range(len(labeled))]

    assert seen == [(0, 0), (0, 1), (0, 2)] + [(2, f) for f in range(SYNTHETIC_EPISODE_LENGTHS[2])]


def test_terminal_frame_must_lie_inside_the_episode(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0))
    with pytest.raises(ValueError, match="outside"):
        ReturnLabeledDataset(dataset, OUTCOMES, VALUE_CONFIG, terminal_frames={0: SYNTHETIC_EPISODE_LENGTHS[0]})


def test_max_episode_length_check_and_fallback_use_the_truncated_length(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0))
    outcomes = {0: True, 1: True, 2: True}
    terminals = {0: 1, 1: 2, 2: 0}

    resolved = ReturnLabeledDataset(dataset, outcomes, {**VALUE_CONFIG, "max_episode_length": None}, terminal_frames=terminals)

    assert resolved.config.max_episode_length == 3


def test_records_load_with_extra_fields(tmp_path):
    from open_badger.data import load_episode_records

    write_records(tmp_path / "o.json", {0: {"success": True, "first_success_frame": 4, "split": "valid"}})

    assert load_episode_records(tmp_path / "o.json") == {
        0: {"success": True, "first_success_frame": 4, "split": "valid"}
    }


def test_validation_split_comes_from_the_outcomes_file(tmp_path, synthetic_lerobot_root):
    write_records(synthetic_lerobot_root / OUTCOMES_RELATIVE_PATH, {
        0: {"success": True, "first_success_frame": 3, "split": "train"},
        1: {"success": False, "split": "valid"},
        2: {"success": False, "split": "valid"},
    })
    data = {
        "source": {"backend": "local", "dataset_id": "test/synthetic", "root": str(synthetic_lerobot_root)},
        "features": {"image_keys": []}, "sampling": {"action_horizon": 0},
        "loader": {"batch_size": 2, "num_workers": 0}, "validation": {"split": "valid"},
    }
    (tmp_path / "data.yaml").write_text(json.dumps(data))
    (tmp_path / "job.yaml").write_text(json.dumps({
        "model": {"config": str(REPO_ROOT / "configs/models/vla/qwen3.5-2b.yaml")},
        "data": {"config": "unused.yaml"},
    }))
    args = train_script._build_parser().parse_args(
        ["--config", str(tmp_path / "job.yaml"), "--data-config", str(tmp_path / "data.yaml")]
    )

    _, data_config, train_set, _, validation_sets = train_script._prepare_training_data(args)

    assert data_config["validation"]["resolved_episodes"] == {"failure": [1, 2]}
    assert set(validation_sets) == {"failure"}
    assert len(train_set) == 4 and train_set[3]["return_class"].item() == 0


def test_robocasa_data_config_composes_with_every_critic_job():
    from open_badger.training.training import load_training_config

    for job in ("train_value_critic", "train_dinov2_critic", "train_vjepa2_critic"):
        model_config, data_config = load_training_config(
            REPO_ROOT / f"configs/training/{job}.yaml",
            data_config_path=REPO_ROOT / "configs/data/robocasa_value_critic.yaml",
        )
        assert data_config["source"]["root"] == "datasets/robocasa-atomic"
        assert data_config["validation"]["split"] == "valid"
        assert len(data_config["features"]["image_keys"]) == 3
        assert model_config["value"]["max_episode_length"] >= 1050


def prepare_with_source_filter(tmp_path, synthetic_lerobot_root, records, source_filter):
    outcomes_path = synthetic_lerobot_root / OUTCOMES_RELATIVE_PATH
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    outcomes_path.write_text(json.dumps({"episodes": {str(k): v for k, v in records.items()}}))
    data = {
        "source": {"backend": "local", "dataset_id": "test/synthetic", "root": str(synthetic_lerobot_root)},
        "features": {"image_keys": []}, "sampling": {"action_horizon": 0},
        "loader": {"batch_size": 2, "num_workers": 0}, "validation": {"split": "valid"},
        "source_filter": source_filter,
    }
    (tmp_path / "data.yaml").write_text(json.dumps(data))
    (tmp_path / "job.yaml").write_text(json.dumps({
        "model": {"config": str(REPO_ROOT / "configs/models/vla/qwen3.5-2b.yaml")},
        "data": {"config": "unused.yaml"},
    }))
    args = train_script._build_parser().parse_args(
        ["--config", str(tmp_path / "job.yaml"), "--data-config", str(tmp_path / "data.yaml")]
    )
    return train_script._prepare_training_data(args)


SOURCE_FILTER = {"sources": ["rollout"], "policy_prefixes": ["gr00t"]}


def test_source_filter_removes_humans_from_training_and_validation(tmp_path, synthetic_lerobot_root):
    rollout = {"source": "rollout", "policy": "gr00tFMPretrainAll"}
    human = {"source": "human", "policy": "human"}
    records = {
        0: {"success": True, "split": "valid", **human},
        1: {"success": True, "split": "train", **rollout},
        2: {"success": False, "split": "valid", **rollout},
    }

    _, data_config, train_set, _, validation_sets = prepare_with_source_filter(
        tmp_path, synthetic_lerobot_root, records, SOURCE_FILTER
    )

    assert data_config["validation"]["resolved_episodes"] == {"failure": [2]}
    assert data_config["source"]["episodes"] == [1]
    assert set(validation_sets) == {"failure"}
    assert {train_set[i]["episode_index"].item() for i in range(len(train_set))} == {1}


def test_source_filter_fails_on_unknown_provenance(tmp_path, synthetic_lerobot_root):
    records = {
        0: {"success": True, "split": "train", "source": "rollout", "policy": "gr00tFMPretrainAll"},
        1: {"success": True, "split": "train"},
        2: {"success": False, "split": "valid", "source": "rollout", "policy": "gr00tFMPretrainAll"},
    }
    with pytest.raises(ValueError, match="no known source and policy"):
        prepare_with_source_filter(tmp_path, synthetic_lerobot_root, records, SOURCE_FILTER)
