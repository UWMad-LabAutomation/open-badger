"""Job config composition: referenced model and data files, strategies, variants and overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from open_badger.config import load_training_config


def test_load_training_config_composes_referenced_model_and_data_configs():
    repository_root = Path(__file__).resolve().parents[1]

    model_config, data_config = load_training_config(
        repository_root / "configs/training/vla/molmoact2.yaml"
    )

    assert model_config["model"]["name"] == "molmoact2"
    assert model_config["finetuning"]["selected_strategy"] == "lora"
    assert model_config["data"]["sampling"]["action_horizon"] == 10
    assert model_config["training"]["logging"]["every_steps"] == 10
    assert model_config["training"]["logging"]["tensorboard"]["enabled"] is False
    assert data_config["loader"]["shuffle"] is True
    assert "manifest" not in data_config

def test_load_training_config_supports_strategy_override():
    repository_root = Path(__file__).resolve().parents[1]

    model_config, _ = load_training_config(
        repository_root / "configs/training/vla/molmoact2.yaml",
        strategy="full_finetune",
    )

    assert model_config["finetuning"]["selected_strategy"] == "full_finetune"
    assert model_config["finetuning"]["action_expert_only"] is False

def test_model_variant_and_overrides_compose_one_model_file(tmp_path):
    (tmp_path / "model.yaml").write_text(
        "runtime: {device: cuda:0}\n"
        "finetuning: {optimizer: {eps: 1.0e-6}}\n"
        "variants:\n"
        "  small: {model: {name: small}, input: {size: [8, 8], names: [a, b]}, "
        "finetuning: {strategies: {full: {}}}}\n"
        "  large: {model: {name: large}, finetuning: {strategies: {full: {}}}}\n"
    )
    (tmp_path / "data.yaml").write_text("loader: {}\n")

    def job(model_lines):
        path = tmp_path / "job.yaml"
        path.write_text("model:\n  config: model.yaml\n  strategy: full\n" + model_lines + "data:\n  config: data.yaml\n")
        return path

    config, _ = load_training_config(job("  variant: small\n  overrides:\n    input: {names: [c]}\n"))
    assert config["model"]["name"] == "small" and config["runtime"]["device"] == "cuda:0"
    assert config["input"] == {"size": [8, 8], "names": ["c"]}
    assert config["finetuning"]["optimizer"]["eps"] == 1.0e-6
    assert "variants" not in config

    with pytest.raises(ValueError, match="one of: large, small"):
        load_training_config(job(""))
    with pytest.raises(ValueError, match="one of: large, small"):
        load_training_config(job("  variant: medium\n"))

def test_model_variant_requires_a_file_with_variants(tmp_path):
    (tmp_path / "model.yaml").write_text("finetuning: {strategies: {full: {}}}\n")
    (tmp_path / "data.yaml").write_text("loader: {}\n")
    (tmp_path / "job.yaml").write_text(
        "model: {config: model.yaml, strategy: full, variant: small}\ndata: {config: data.yaml}\n"
    )

    with pytest.raises(ValueError, match="defines no variants"):
        load_training_config(tmp_path / "job.yaml")

def test_action_expert_only_is_a_finetuning_strategy():
    repository_root = Path(__file__).resolve().parents[1]

    model_config, _ = load_training_config(
        repository_root / "configs/training/vla/molmoact2.yaml",
        strategy="action_expert_only",
    )

    assert model_config["finetuning"]["selected_strategy"] == "action_expert_only"
    assert model_config["finetuning"]["strategies"]["action_expert_only"][
        "train_mode_vlm"
    ] == "freeze"

def test_action_expert_only_is_independent_of_full_finetune_method():
    repository_root = Path(__file__).resolve().parents[1]

    model_config, _ = load_training_config(
        repository_root / "configs/training/vla/molmoact2.yaml",
        strategy="full_finetune",
    )

    model_config["finetuning"]["action_expert_only"] = True
    assert model_config["finetuning"]["selected_strategy"] == "full_finetune"
    assert model_config["finetuning"]["action_expert_only"] is True
