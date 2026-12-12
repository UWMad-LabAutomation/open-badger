"""Config composition: ``extends`` masters, job files, and every shipped config of the paper's experiments."""

from __future__ import annotations

from pathlib import Path

import pytest

from open_badger.config import load_training_config, read_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CRITIC_JOBS = CONFIGS / "experiments/critic"
ORIGINAL_SPLIT = "datasets/robocasa-atomic-17/meta/critic_split.json"
REVISED_SPLIT = "datasets/robocasa-atomic-17/meta/critic_split_jepa_critic_1.json"


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_extends_merges_mappings_and_replaces_lists_and_scalars(tmp_path):
    write(tmp_path / "master.yaml", "a: {x: 1, y: [1, 2], z: {k: 1}}\nb: 1\n")
    child = write(tmp_path / "child.yaml", "extends: master.yaml\na: {y: [3], z: null, w: 4}\nb: 2\n")

    assert read_config(child) == {"a": {"x": 1, "y": [3], "z": None, "w": 4}, "b": 2}


def test_extends_resolves_paths_relative_to_the_file_naming_them(tmp_path):
    (tmp_path / "base").mkdir()
    write(tmp_path / "base/root.yaml", "a: 1\nb: 1\n")
    write(tmp_path / "base/mid.yaml", "extends: root.yaml\nb: 2\nc: 2\n")
    write(tmp_path / "other.yaml", "d: 5\nc: 0\n")
    child = write(tmp_path / "child.yaml", "extends: [base/mid.yaml, other.yaml]\nc: 3\n")

    assert read_config(child) == {"a": 1, "b": 2, "c": 3, "d": 5}


def test_extends_rejects_cycles_missing_files_and_non_mappings(tmp_path):
    write(tmp_path / "a.yaml", "extends: b.yaml\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        read_config(tmp_path / "a.yaml")
    write(tmp_path / "missing.yaml", "extends: nope.yaml\n")
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        read_config(tmp_path / "missing.yaml")
    write(tmp_path / "list.yaml", "- 1\n")
    with pytest.raises(TypeError, match="mapping"):
        read_config(tmp_path / "list.yaml")


def test_job_composes_model_and_data_masters_with_overrides_and_strategy(tmp_path):
    write(tmp_path / "model.yaml", "finetuning: {strategies: {full: {}, head: {}}}\ntraining: {seed: 1}\n")
    write(tmp_path / "data.yaml", "loader: {batch_size: 4}\n")
    job = write(
        tmp_path / "job.yaml",
        "model: {config: model.yaml, strategy: head, overrides: {training: {seed: 2}}}\n"
        "data: {config: data.yaml, overrides: {loader: {batch_size: 8}}}\n",
    )

    model, data = load_training_config(job)

    assert model["finetuning"]["selected_strategy"] == "head"
    assert model["training"]["seed"] == 2 and data["loader"]["batch_size"] == 8
    assert load_training_config(job, strategy="full")[0]["finetuning"]["selected_strategy"] == "full"
    with pytest.raises(ValueError, match="Unknown fine-tuning strategy"):
        load_training_config(job, strategy="lora")


def test_every_shipped_config_resolves():
    paths = sorted(CONFIGS.rglob("*.yaml"))
    assert len(paths) > 15
    for path in paths:
        assert "extends" not in read_config(path), path


def test_final_critic_is_the_master_recipe_on_the_revised_split():
    model, data = load_training_config(CRITIC_JOBS / "jepa_state_value.yaml")

    assert model["model"]["name"] == "latent_critic" and model["input"]["use_actions"] is False
    assert model["finetuning"]["selected_strategy"] == "full_finetune"
    assert (model["value"]["num_bins"], model["value"]["failure_penalty"]) == (201, 1050.0)
    assert model["finetuning"]["optimizer"]["learning_rate"] == 3.0e-4
    assert model["training"]["epochs"] == 5 and model["training"]["gradient_accumulation_steps"] == 2
    assert model["training"]["validation"]["every_steps"] == 305
    assert set(model["training"]["checkpointing"]["extra_best_metrics"]) == {"best_autonomous", "best_post_divergence"}
    assert model["supervision_weighting"]["profile"] == "uniform"
    assert len(model["input"]["task_names"]) == 17 and model["supervision_weighting"]["onsets"]["PickPlaceCounterToCabinet"] == 32
    assert data["split"]["path"] == REVISED_SPLIT and data["source_filter"] is None
    assert data["loader"]["batch_size"] == 64 and data["latents"]["anchor_stride"] == 16
    assert data["validation"]["group_by"] == "task_source"


def test_original_split_ablations_change_only_what_the_paper_changes():
    base_model, base_data = load_training_config(CRITIC_JOBS / "jepa_state_value.yaml")
    model, data = load_training_config(CRITIC_JOBS / "jepa_state_value_original_split.yaml")
    assert {k: v for k, v in model.items() if k != "data"} == {k: v for k, v in base_model.items() if k != "data"}
    assert data == {**base_data, "split": {**base_data["split"], "path": ORIGINAL_SPLIT}}

    actions, actions_data = load_training_config(CRITIC_JOBS / "jepa_action_conditioned.yaml")
    assert actions["input"]["use_actions"] is True and actions["training"]["checkpointing"]["extra_best_metrics"] is None
    assert actions_data["split"]["path"] == ORIGINAL_SPLIT and actions_data["validation"]["group_by"] == "task"

    weighted, weighted_data = load_training_config(CRITIC_JOBS / "jepa_state_value_divergence_weighted.yaml")
    assert weighted["supervision_weighting"]["profile"] == "onset_ramp" and weighted["supervision_weighting"]["min_weight"] == 0.25
    assert weighted["supervision_weighting"]["onsets"] == base_model["supervision_weighting"]["onsets"]
    assert weighted["training"]["checkpointing"]["extra_best_metrics"]["best_autonomous"] == "val_autonomous/expected_return_mae"
    assert weighted_data["split"]["path"] == ORIGINAL_SPLIT


def test_resnet_baseline_shares_the_data_and_value_setup_of_the_final_critic():
    final_model, final_data = load_training_config(CRITIC_JOBS / "jepa_state_value.yaml")
    model, data = load_training_config(CRITIC_JOBS / "resnet18_state_value.yaml")

    assert model["model"]["name"] == "resnet18_image_critic"
    assert model["value"] == {k: v for k, v in final_model["value"].items() if k != "head_hidden_dim"}
    assert model["input"]["task_names"] == final_model["input"]["task_names"]
    for key in ("epochs", "gradient_accumulation_steps", "seed", "validation", "checkpointing"):
        assert model["training"][key] == final_model["training"][key]
    for key in ("source", "source_filter", "split", "validation", "features"):
        assert data[key] == final_data[key]
    assert data["loader"]["batch_size"] == final_data["loader"]["batch_size"]


def test_divergence_study_reads_the_autonomous_rollouts_of_the_original_split():
    analysis = read_config(CONFIGS / "analysis/divergence.yaml")
    _, data = load_training_config(CONFIGS.parent / analysis["job"])

    assert data["source_filter"] == {"sources": ["rollout"], "policy_prefixes": ["gr00t"]}
    assert data["split"]["path"] == ORIGINAL_SPLIT


def test_advantage_labels_score_the_final_critic():
    config = read_config(CONFIGS / "analysis/advantages.yaml")
    job_model, _ = load_training_config(CONFIGS.parent / config["job"])

    assert config["critics"]["state_value"]["config"] == config["job"]
    assert job_model["supervision_weighting"]["onsets"]["OpenDrawer"] == 224
    assert config["advantage"]["n_step"] == 16


def test_groot_master_and_launch_jobs_extend_the_sagemaker_master():
    groot = read_config(CONFIGS / "models/groot_n1_5.yaml")
    critic_onsets = read_config(CONFIGS / "analysis/divergence_onsets.yaml")["supervision_weighting"]["onsets"]
    assert groot["labels"]["onsets"] == {task: critic_onsets[task] for task in groot["labels"]["onsets"]}

    master = read_config(CONFIGS / "launch/sagemaker.yaml")
    full = read_config(CONFIGS / "launch/groot.yaml")
    single = read_config(CONFIGS / "launch/groot_1gpu.yaml")
    sim = read_config(CONFIGS / "launch/sim.yaml")
    gate = read_config(CONFIGS / "launch/sim_gate.yaml")

    assert full["role_arn"] == single["role_arn"] == sim["role_arn"] == master["role_arn"]
    assert full["training"]["config"] == single["training"]["config"] == "configs/models/groot_n1_5.yaml"
    assert full["instance_type"] == "ml.g6e.12xlarge" and full["training"].get("args", []) == []
    assert single["instance_type"] == "ml.g6e.2xlarge" and single["training"]["args"][0] == "--sequential"
    assert sim["sim"]["mode"] == "eval" and sim["sim"]["policies"] == ["pretrain_all", "sl", "recap", "recap_plus"]
    assert gate["sim"]["mode"] == "gate" and gate["max_runtime_seconds"] == 3600 and gate["image_uri"] == sim["image_uri"]
    assert all(read_config(CONFIGS.parent / c["training"]["config"]) for c in (full, single))
    assert read_config(CONFIGS.parent / sim["sim"]["config"])["tasks"]
