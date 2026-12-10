"""Composition of job, model and data YAML configs into the mappings models and datasets are built from."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def load_training_config(
    config_path: str | Path,
    *,
    strategy: str | None = None,
    data_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and compose the job, model, and data YAML configurations.

    ``data_config_path`` replaces the data YAML the job config names.
    """
    job_path = Path(config_path).expanduser().resolve()
    job_config = _read_yaml_mapping(job_path)
    model_section = job_config.get("model")
    data_section = job_config.get("data")
    if not isinstance(model_section, Mapping) or not model_section.get("config"):
        raise ValueError("Training config must define model.config.")
    if not isinstance(data_section, Mapping) or not data_section.get("config"):
        raise ValueError("Training config must define data.config.")

    model_path = (job_path.parent / str(model_section["config"])).resolve()
    data_path = (
        Path(data_config_path).expanduser().resolve()
        if data_config_path
        else (job_path.parent / str(data_section["config"])).resolve()
    )
    model_config = _select_model_variant(
        _read_yaml_mapping(model_path), model_section.get("variant"), model_path
    )
    model_config = _apply_overrides(model_config, model_section.get("overrides"), "model")
    data_config = _apply_overrides(
        _read_yaml_mapping(data_path), data_section.get("overrides"), "data"
    )

    finetuning = dict(model_config.get("finetuning", {}) or {})
    selected_strategy = strategy or str(model_section.get("strategy", "lora"))
    strategies = finetuning.get("strategies", {}) or {}
    if selected_strategy not in strategies:
        available = ", ".join(sorted(str(strat) for strat in strategies)) or "none"
        raise ValueError(
            f"Unknown fine-tuning strategy {selected_strategy!r}; available strategies: {available}."
        )
    finetuning["selected_strategy"] = selected_strategy
    finetuning["action_expert_only"] = bool(finetuning.get("action_expert_only", False))
    model_config["finetuning"] = finetuning
    job_training = job_config.get("training", {}) or {}
    if not isinstance(job_training, Mapping):
        raise TypeError("Training config's training section must be a mapping.")
    model_training = dict(model_config.get("training", {}) or {})
    model_logging = dict(model_training.get("logging", {}) or {})
    job_logging = job_training.get("logging", {}) or {}
    if not isinstance(job_logging, Mapping):
        raise TypeError("Training config's training.logging section must be a mapping.")
    for key, value in job_logging.items():
        if key in {"tensorboard", "wandb"} and isinstance(value, Mapping):
            backend_config = dict(model_logging.get(key, {}) or {})
            backend_config.update(value)
            model_logging[key] = backend_config
        else:
            model_logging[key] = value
    if job_logging:
        model_training["logging"] = model_logging
        model_config["training"] = model_training
    model_config["data"] = data_config
    return model_config, data_config

def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge nested mappings; any other value, lists included, is replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

def _apply_overrides(config: dict[str, Any], overrides: Any, section: str) -> dict[str, Any]:
    if not overrides:
        return config
    if not isinstance(overrides, Mapping):
        raise TypeError(f"Training config's {section}.overrides must be a mapping.")
    return _deep_merge(config, overrides)

def _select_model_variant(
    model_config: dict[str, Any], variant: str | None, path: Path
) -> dict[str, Any]:
    """Resolve a model YAML's ``variants`` section: shared settings merged with the chosen variant."""
    variants = model_config.pop("variants", None)
    if variants is None:
        if variant is not None:
            raise ValueError(f"{path.name} defines no variants, but model.variant is {variant!r}.")
        return model_config
    if not isinstance(variants, Mapping):
        raise TypeError(f"The variants section of {path.name} must be a mapping.")
    if variant not in variants:
        available = ", ".join(sorted(str(name) for name in variants))
        raise ValueError(f"{path.name} needs model.variant to be one of: {available}.")
    return _deep_merge(model_config, variants[variant])

def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file does not exist: {path}") from exc
    if not isinstance(loaded, dict):
        raise TypeError(f"Configuration file must contain a YAML mapping: {path}")
    return loaded
