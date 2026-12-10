"""Run local OpenBadger training or a one-batch model smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    DatasetMetadata,
    LatentCache,
    LatentWindowDataset,
    ReturnConfig,
    ReturnLabeledDataset,
    effective_episode_lengths,
    episode_sources,
    excluded_episodes,
    load_episode_records,
    observation_history_stride,
    open_lerobot_dataset,
    read_frame_columns,
    selected_episode_lengths,
    split_validation_episodes,
)
from open_badger.logging import ExperimentLogger, default_run_name
from open_badger.training.checkpointing import TrainingCheckpointManager
from open_badger.training.supervision_weights import phase_ratios
from open_badger.training.training import (
    build_model,
    build_lr_schedule,
    build_optimizer,
    build_training_dataloader,
    evaluate,
    load_training_config,
    seed_training,
    train,
)


def _run_vla_smoke_test(model: torch.nn.Module, batches: Any) -> None:
    model.train()
    try:
        batch = next(iter(batches))
    except StopIteration as exc:
        raise ValueError("The training dataset produced no batches.") from exc

    with torch.no_grad():
        result = model.training_step(batch)
    loss = result.get("loss") if isinstance(result, Mapping) else None
    if not torch.is_tensor(loss) or loss.numel() != 1:
        raise TypeError("VLA smoke test expected training_step() to return a scalar loss.")
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("VLA smoke-test loss is not finite.")
    metrics = result.get("metrics", {})
    print(f"VLA forward/loss smoke test passed: loss={loss.detach().float().item():.6f}")
    if isinstance(metrics, Mapping):
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {name}: {value}")


def _run_vla_inference_smoke_test(model: torch.nn.Module, batches: Any) -> None:
    predict_from_batch = getattr(model, "predict_action_chunk_from_batch", None)
    if not callable(predict_from_batch):
        raise TypeError("VLA models must implement predict_action_chunk_from_batch().")
    model.eval()
    try:
        batch = next(iter(batches))
    except StopIteration as exc:
        raise ValueError("The VLA inference dataset produced no batches.") from exc

    # Predict from observations only; drop the supervised target and its mask.
    if isinstance(batch, Mapping):
        batch = {
            key: value for key, value in batch.items() if key not in {"action", "action_is_pad"}
        }
    with torch.inference_mode():
        actions = predict_from_batch(batch)
    if not torch.is_tensor(actions) or actions.ndim != 3:
        raise TypeError(
            "VLA inference smoke test expected an action tensor with shape "
            "[batch, horizon, action_dim]."
        )
    if actions.shape[0] != 1 or actions.shape[1] < 1 or actions.shape[2] < 1:
        raise ValueError(f"Unexpected predicted action chunk shape: {tuple(actions.shape)}.")
    if not bool(torch.isfinite(actions).all()):
        raise FloatingPointError("VLA produced non-finite actions.")
    print(
        "VLA inference smoke test passed: "
        f"action_shape={tuple(actions.shape)}, "
        f"range=[{actions.min().item():.4f}, {actions.max().item():.4f}]"
    )


def _print_parameter_summary(model: torch.nn.Module) -> None:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    percentage = 0.0 if total == 0 else 100.0 * trainable / total
    print(
        f"Trainable parameters: {trainable:,} / {total:,} "
        f"({percentage:.3f}%)"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/training/train.yaml",
        help="High-level training YAML config.",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        help="Data YAML to use instead of the one the training config names.",
    )
    parser.add_argument("--dataset-id", help="Override data.source.dataset_id.")
    parser.add_argument(
        "--backend",
        choices=("huggingface", "local"),
        help="Override data.source.backend.",
    )
    parser.add_argument("--data-root", type=Path, help="Override data.source.root.")
    parser.add_argument(
        "--outcomes-path",
        type=Path,
        help="Override data.source.outcomes_path (episode success/failure JSON for value critics).",
    )
    parser.add_argument(
        "--episodes",
        nargs="+",
        type=int,
        help="Override data.source.episodes with selected episode indices.",
    )
    parser.add_argument(
        "--image-keys",
        nargs="+",
        help="Override data.features.image_keys with selected camera features.",
    )
    parser.add_argument(
        "--normalize-gripper",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override data.embodiment.normalize_gripper.",
    )
    parser.add_argument(
        "--all-sources",
        action="store_true",
        help="Ignore data.source_filter (keep human demonstrations), e.g. to evaluate a critic trained with them.",
    )
    parser.add_argument("--revision", help="Override data.source.revision.")
    parser.add_argument("--strategy", help="Override the configured fine-tuning strategy.")
    parser.add_argument(
        "--action-expert-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train only action-expert parameters alongside the selected fine-tuning method.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override gradient checkpointing for the selected fine-tuning method.",
    )
    parser.add_argument("--batch-size", type=int, help="Override data.loader.batch_size.")
    parser.add_argument("--num-workers", type=int, help="Override data.loader.num_workers.")
    parser.add_argument(
        "--max-updates",
        "--max-steps",
        dest="max_steps",
        type=int,
        help="Target total number of training updates (not epochs). Takes precedence over --epochs.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        help="Train for this many passes over the training frames (converted to updates). "
        "Overrides training.epochs / training.max_steps in the model config.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Override the root directory for local strategy-specific checkpoints.",
    )
    parser.add_argument(
        "--resume-from",
        help="Resume from a checkpoint directory, 'latest', or 'auto' (latest if one "
        "exists, else start fresh; for preemptible jobs that restart themselves).",
    )
    parser.add_argument("--log-every-steps", type=int, help="Override training.logging.every_steps.")
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable TensorBoard logging.",
    )
    parser.add_argument("--tensorboard-dir", type=Path, help="Override TensorBoard log directory.")
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Weights & Biases logging.",
    )
    parser.add_argument("--wandb-project", help="Override the W&B project.")
    parser.add_argument("--wandb-entity", help="Override the W&B entity.")
    parser.add_argument("--wandb-run-name", help="Override the W&B run name.")
    parser.add_argument(
        "--wandb-run-id",
        help="Stable W&B run id; a restarted job with the same id resumes the same run "
        "(also read from OPEN_BADGER_RUN_ID).",
    )
    parser.add_argument("--wandb-group", help="Override the W&B run group.")
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        help="Override W&B logging mode.",
    )
    smoke_tests = parser.add_mutually_exclusive_group()
    smoke_tests.add_argument(
        "--vla-smoke-test",
        "--smoke-test",
        dest="vla_smoke_test",
        action="store_true",
        help="Run one VLA forward/loss batch without backward or optimizer updates.",
    )
    smoke_tests.add_argument(
        "--vla-inference-smoke-test",
        "--inference-smoke-test",
        dest="vla_inference_smoke_test",
        action="store_true",
        help="Predict one VLA action chunk from a real observation batch.",
    )
    return parser


def _apply_gradient_checkpointing_override(
    model_config: dict[str, Any],
    enabled: bool | None,
) -> None:
    if enabled is None:
        return
    finetuning = dict(model_config.get("finetuning", {}) or {})
    strategy = str(finetuning.get("selected_strategy", "lora"))
    strategies = dict(finetuning.get("strategies", {}) or {})
    strategy_config = dict(strategies[strategy])
    strategy_config["gradient_checkpointing"] = enabled
    strategies[strategy] = strategy_config
    finetuning["strategies"] = strategies
    model_config["finetuning"] = finetuning


# Validation losses worth reading at a glance; the predictive critics report some of these.
HEADLINE_VALIDATION_LOSSES = ("loss_total", "loss_q", "loss_pred", "loss_duration", "loss_outcome")


def _file_validation_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    """Keep the headline validation losses under ``val/``; file the rest where W&B keeps them out of the way.

    Other pooled metrics go to ``val_metrics/`` and per-group ones to ``val_groups/``. Metrics from
    models that report none of the headline losses are left as they are.
    """
    if not any(f"val/{name}" in metrics for name in HEADLINE_VALIDATION_LOSSES):
        return dict(metrics)
    filed: dict[str, float] = {}
    for key, value in metrics.items():
        rest = key.removeprefix("val/")
        if rest == key:
            filed[key] = value
        elif "/" in rest:
            filed[f"val_groups/{rest}"] = value
        elif rest in HEADLINE_VALIDATION_LOSSES:
            filed[key] = value
        else:
            filed[f"val_metrics/{rest}"] = value
    return filed


class _ValidationFilingLogger:
    """Wraps the experiment logger so validation metrics are filed by importance."""

    def __init__(self, logger: ExperimentLogger) -> None:
        self.logger = logger

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        self.logger.log_metrics(_file_validation_metrics(metrics), step=step)

    def close(self) -> None:
        self.logger.close()


def _prepare_training_data(
    args: argparse.Namespace, held_out: str = "valid"
) -> tuple[dict[str, Any], dict[str, Any], Dataset, DatasetMetadata, dict[str, Dataset]]:
    """Datasets for a run; ``held_out="test"`` returns the fixed test episodes as the held-out groups."""
    if held_out not in ("valid", "test"):
        raise ValueError("held_out must be 'valid' or 'test'.")
    model_config, data_config = load_training_config(
        args.config, strategy=args.strategy, data_config_path=args.data_config
    )
    _apply_gradient_checkpointing_override(model_config, args.gradient_checkpointing)
    model_training = model_config.get("training", {}) or {}
    seed = model_training.get("seed")
    if seed is not None:
        seed_training(int(seed))
    finetuning_config = dict(model_config.get("finetuning", {}) or {})
    if args.action_expert_only is not None:
        finetuning_config["action_expert_only"] = args.action_expert_only
    model_config["finetuning"] = finetuning_config
    source = dict(data_config.get("source", {}) or {})
    if args.dataset_id is not None:
        source["dataset_id"] = args.dataset_id
    if args.revision is not None:
        source["revision"] = args.revision
    if args.backend is not None:
        source["backend"] = args.backend
    if args.data_root is not None:
        source["root"] = str(args.data_root)
    if args.episodes is not None:
        source["episodes"] = args.episodes
    if args.outcomes_path is not None:
        source["outcomes_path"] = str(args.outcomes_path)
    data_config["source"] = source
    if args.all_sources:
        data_config["source_filter"] = None
    if args.image_keys is not None:
        data_config.setdefault("features", {})["image_keys"] = args.image_keys
    if args.normalize_gripper is not None:
        embodiment_config = dict(data_config.get("embodiment", {}) or {})
        embodiment_config["normalize_gripper"] = args.normalize_gripper
        data_config["embodiment"] = embodiment_config

    full = open_lerobot_dataset(data_config)
    if len(full) == 0:
        raise ValueError("The selected dataset episodes contain no frames.")
    value_config = model_config.get("value")
    outcomes = return_config = records = terminal_frames = None
    if value_config:
        # Value critics train on per-frame return classes derived from episode outcomes.
        outcomes_path = source.get("outcomes_path") or Path(full.root) / OUTCOMES_RELATIVE_PATH
        records = load_episode_records(outcomes_path)
        outcomes = {episode: bool(record["success"]) for episode, record in records.items()}
        terminal_frames = {
            episode: record.get("first_success_frame") for episode, record in records.items()
        }
        labeled = effective_episode_lengths(
            selected_episode_lengths(full), outcomes, terminal_frames
        )
        # Resolved once from every candidate episode so train and validation share a bin grid.
        return_config = ReturnConfig.from_mapping(
            value_config, longest_episode=max(labeled.values())
        )
    candidates = sorted(full.episodes if full.episodes is not None else range(full.meta.total_episodes))
    test_episodes = set(_test_episodes(data_config))
    source_filter = data_config.get("source_filter")
    excluded: set[int] = set()
    if source_filter:
        if records is None:
            raise ValueError("data.source_filter needs episode outcomes (value critics).")
        excluded = excluded_episodes(records, source_filter, [*candidates, *test_episodes])
        candidates = [e for e in candidates if e not in excluded]
        test_episodes -= excluded
        labeled = {e: n for e, n in labeled.items() if e not in excluded}
        return_config = ReturnConfig.from_mapping(
            value_config, longest_episode=max(labeled.values())
        )
    all_candidates = candidates
    candidates = [e for e in candidates if e not in test_episodes]
    if held_out == "test":
        if not test_episodes:
            raise ValueError("data.split.path lists no test episodes.")
        test_validation = {**(data_config.get("validation") or {}), "episodes": sorted(test_episodes)}
        validation_episodes = _split_validation(
            {**data_config, "validation": test_validation}, all_candidates, outcomes, records
        )
    else:
        validation_episodes = _split_validation(data_config, candidates, outcomes, records)
    latent_options = _latent_options(data_config, model_config, full) if data_config.get("latents") else None

    def wrap(dataset: Any) -> Dataset:
        if not value_config:
            return dataset
        if latent_options is not None:
            return LatentWindowDataset(
                dataset, outcomes, value_config, config=return_config,
                terminal_frames=terminal_frames, records=records, **latent_options,
            )
        return ReturnLabeledDataset(
            dataset, outcomes, value_config, config=return_config, terminal_frames=terminal_frames
        )

    train_raw = full
    validation_sets: dict[str, Dataset] = {}
    if validation_episodes or test_episodes or excluded:
        held_out = {e for episodes in validation_episodes.values() for e in episodes}
        data_config["source"]["episodes"] = [e for e in candidates if e not in held_out]
        train_raw = open_lerobot_dataset(data_config)
    if validation_episodes:
        data_config["validation"] = {
            **(data_config.get("validation") or {}),
            "resolved_episodes": validation_episodes,
        }
        if data_config["validation"].get("group_by") == "task_source":
            pools = {
                pool: [name for name in validation_episodes if name.split("/")[1] == source]
                for pool, source in (("autonomous", "rollout"), ("human", "human"))
            }
            data_config["validation"]["pools"] = {pool: names for pool, names in pools.items() if names}
        stride = max(1, int((data_config["validation"] or {}).get("frame_stride", 1)))
        for group, episodes in validation_episodes.items():
            group_dataset = wrap(open_lerobot_dataset(data_config, episodes=episodes))
            validation_sets[group] = Subset(group_dataset, range(0, len(group_dataset), stride))
    metadata = DatasetMetadata.from_lerobot(train_raw)
    model_config["data"] = data_config
    return model_config, data_config, wrap(train_raw), metadata, validation_sets


def _test_episodes(data_config: Mapping[str, Any]) -> list[int]:
    """Episodes of ``data.split.path`` (scripts/prepare_critic_split.py) kept out of training."""
    path = (data_config.get("split") or {}).get("path")
    if not path:
        return []
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found; create it with scripts/prepare_critic_split.py.")
    return [int(e) for e in json.loads(Path(path).read_text(encoding="utf-8"))["test_episodes"]]


def _latent_options(
    data_config: Mapping[str, Any], model_config: Mapping[str, Any], dataset: Any
) -> dict[str, Any]:
    """Keyword arguments for ``LatentWindowDataset``, shared by the train and validation sets."""
    sampling = data_config.get("sampling", {}) or {}
    latents = data_config["latents"]
    options = {
        "history_steps": int(sampling.get("observation_history_steps", 1)),
        "history_stride": observation_history_stride(sampling, fps=float(dataset.meta.fps)),
        "horizon": int(sampling.get("action_horizon", 0)),
        "anchor_stride": int(latents["anchor_stride"]),
    }
    cache = LatentCache(latents["cache_dir"])
    cache.check({**options, "camera_keys": list(data_config["features"]["image_keys"])})
    predictive = model_config.get("predictive", {}) or {}
    return {
        **options,
        "cache": cache,
        "columns": read_frame_columns(dataset.root, ("observation.state", "action")),
        "task_names": list((model_config.get("input", {}) or {}).get("task_names") or []),
        "load_future": float(predictive.get("loss_weight", 0.0)) > 0,
    }


def _split_validation(
    data_config: Mapping[str, Any],
    candidates: list[int],
    outcomes: Mapping[int, bool] | None,
    records: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, list[int]]:
    """Resolve held-out validation episodes into named groups (empty when disabled).

    ``validation.episodes`` lists them explicitly, and ``validation.split`` selects the episodes
    whose outcomes record has that ``split`` value; otherwise ``num_success`` and
    ``num_failure`` are drawn with ``seed``, stratified by episode outcome. ``group_by: task``
    names the groups ``<task>/<outcome>``; ``task_source`` names them ``<task>/<source>/<outcome>``.
    """
    validation = data_config.get("validation") or {}
    explicit = validation.get("episodes")
    split_name = validation.get("split")
    if split_name and not explicit:
        if records is None:
            raise ValueError("validation.split needs episode outcomes with a split field.")
        explicit = [e for e in candidates if records.get(e, {}).get("split") == split_name]
        if not explicit:
            raise ValueError(f"No episodes have split {split_name!r} in the outcomes file.")
    num_success = int(validation.get("num_success", 0))
    num_failure = int(validation.get("num_failure", 0))
    if explicit:
        episodes = sorted({int(e) for e in explicit})
        unknown = sorted(set(episodes) - set(candidates))
        if unknown:
            raise ValueError(f"validation.episodes are not selected training candidates: {unknown}.")
        if outcomes is None:
            groups = {"all": episodes}
        else:
            groups = {
                "success": [e for e in episodes if outcomes[e]],
                "failure": [e for e in episodes if not outcomes[e]],
            }
    elif num_success or num_failure:
        if outcomes is None:
            raise ValueError(
                "validation.num_success/num_failure need episode outcomes (value critics); "
                "list validation.episodes explicitly otherwise."
            )
        _, held_success, held_failure = split_validation_episodes(
            outcomes, candidates, num_success=num_success, num_failure=num_failure,
            seed=int(validation.get("seed", 0)),
        )
        groups = {"success": held_success, "failure": held_failure}
    else:
        return {}
    group_by = validation.get("group_by")
    if group_by in ("task", "task_source"):
        if records is None:
            raise ValueError(f"validation.group_by: {group_by} needs episode outcome records.")
        sources = episode_sources(records, [e for eps in groups.values() for e in eps]) if group_by == "task_source" else {}
        by_task: dict[str, list[int]] = {}
        for name, eps in groups.items():
            for e in eps:
                parts = [str(records[e].get("task")), *([sources[e]] if sources else []), name]
                by_task.setdefault("/".join(parts), []).append(e)
        groups = by_task
    groups = {name: eps for name, eps in groups.items() if eps}
    if sum(len(eps) for eps in groups.values()) >= len(candidates):
        raise ValueError("The validation split leaves no training episodes.")
    return groups


def _apply_loader_overrides(args: argparse.Namespace, data_config: dict[str, Any]) -> None:
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive.")
        data_config.setdefault("loader", {})["batch_size"] = args.batch_size
    elif args.vla_smoke_test or args.vla_inference_smoke_test:
        data_config.setdefault("loader", {})["batch_size"] = 1
    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError("--num-workers must be non-negative.")
        loader_config = data_config.setdefault("loader", {})
        loader_config["num_workers"] = args.num_workers
        if args.num_workers == 0:
            loader_config["persistent_workers"] = False


def _selected_episodes(data_config: Mapping[str, Any]) -> list[int] | None:
    episodes = (data_config.get("source", {}) or {}).get("episodes")
    return None if episodes is None else sorted({int(episode) for episode in episodes})


def _resolve_resume(
    resume_from: str | None,
    checkpoint_manager: TrainingCheckpointManager,
) -> str | None:
    """Turn 'auto' into 'latest' when a checkpoint exists, else None (fresh start)."""
    if resume_from != "auto":
        return resume_from
    return "latest" if (checkpoint_manager.directory / "latest.json").is_file() else None


def _prepare_checkpointing(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    metadata: DatasetMetadata,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    max_updates: int,
    num_samples: int,
    value_identity: Mapping[str, Any] | None = None,
) -> tuple[TrainingCheckpointManager, int, int]:
    model_training = model_config.get("training", {}) or {}
    checkpointing_config = dict(model_training.get("checkpointing", {}) or {})
    save_every_steps = int(checkpointing_config.get("save_every_steps", 1000))
    keep_last_n = int(checkpointing_config.get("keep_last_n", 3))
    if save_every_steps < 1:
        raise ValueError("training.checkpointing.save_every_steps must be positive.")
    if keep_last_n < 1:
        raise ValueError("training.checkpointing.keep_last_n must be positive.")

    repository_root = Path(__file__).resolve().parents[1]
    model_section = model_config.get("model", {}) or {}
    model_name = str(model_section.get("name", "model"))
    checkpoint_root = Path(
        args.checkpoint_dir
        or checkpointing_config.get("directory")
        or "outputs/checkpoints"
    ).expanduser()
    if not checkpoint_root.is_absolute():
        checkpoint_root = repository_root / checkpoint_root

    finetuning = model_config.get("finetuning", {}) or {}
    strategy_method = str(finetuning.get("selected_strategy", "lora"))
    action_expert_only = bool(finetuning.get("action_expert_only", False))
    strategy_name = (
        f"{strategy_method}-action-expert-only" if action_expert_only else strategy_method
    )
    model_checkpoint_config = model_section.get("checkpoint", {}) or {}
    action_feature = metadata.action_feature
    inferred_action_dim = (
        action_feature.shape[-1] if action_feature is not None and action_feature.shape else 0
    )
    checkpoint_action_dim = int(
        data_config.get("features", {}).get("action_dim") or inferred_action_dim
    )
    action_horizon = int(data_config.get("sampling", {}).get("action_horizon", 1))
    if action_horizon > 0 and checkpoint_action_dim < 1:
        raise ValueError("Cannot create a training checkpoint without a known action dimension.")

    checkpoint_directory = (
        checkpoint_root
        / re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
        / re.sub(r"[^A-Za-z0-9._-]+", "_", metadata.dataset_id)
        / re.sub(r"[^A-Za-z0-9._-]+", "_", strategy_name)
    )
    checkpoint_manager = TrainingCheckpointManager(
        checkpoint_directory,
        keep_last_n=keep_last_n,
        identity={
            "model": model_name,
            "strategy": strategy_name,
            "dataset_id": metadata.dataset_id,
            "revision": metadata.revision,
            "base_model": str(model_checkpoint_config.get("repo_id", "")),
            "base_revision": str(model_checkpoint_config.get("revision") or ""),
            "action_horizon": int(data_config.get("sampling", {}).get("action_horizon", 1)),
            "action_dim": checkpoint_action_dim,
            "image_keys": list(data_config.get("features", {}).get("image_keys", ())),
            # Resume reconstructs the shuffled sample order from these values,
            # so any change would silently replay or skip data.
            "episodes": _selected_episodes(data_config),
            "num_samples": num_samples,
            # Return labels depend on the resolved reward/bin settings.
            "value": None if value_identity is None else dict(value_identity),
            # State/action inputs change what the critic scores, so a resume must match.
            "input": dict(model_config.get("input", {}) or {}) or None,
            "latents": data_config.get("latents"),
            "split": data_config.get("split"),
            "batch_size": int(data_config.get("loader", {}).get("batch_size", 1)),
            "shuffle": bool(data_config.get("loader", {}).get("shuffle", True)),
            "drop_last": bool(data_config.get("loader", {}).get("drop_last", False)),
            "gradient_accumulation_steps": int(
                model_training.get("gradient_accumulation_steps", 1)
            ),
            "seed": model_training.get("seed"),
            "sampling": dict(data_config.get("sampling", {}) or {}),
            "finetuning": finetuning,
            **_supervision_identity(model),
        },
    )
    resume_from = (
        args.resume_from
        if args.resume_from is not None
        else checkpointing_config.get("resume_from")
    )
    resume_from = _resolve_resume(resume_from, checkpoint_manager)
    start_update = (
        checkpoint_manager.load(resume_from, model, optimizer)
        if resume_from
        else 0
    )
    if start_update >= max_updates:
        raise ValueError(
            f"Checkpoint is already at update {start_update}; set --max-updates higher "
            "to continue training."
        )
    return checkpoint_manager, start_update, save_every_steps


def _tracked_snapshots(checkpointing: Mapping[str, Any]) -> dict[str, str]:
    """Snapshot name -> validation metric (lower is better): ``best_metric`` is ``best``; ``extra_best_metrics`` adds more."""
    tracked: dict[str, str] = {}
    if checkpointing.get("best_metric"):
        tracked["best"] = str(checkpointing["best_metric"])
    for name, metric in (checkpointing.get("extra_best_metrics") or {}).items():
        if name in tracked or name == "final":
            raise ValueError(f"training.checkpointing.extra_best_metrics cannot reuse the snapshot name {name!r}.")
        tracked[str(name)] = str(metric)
    return tracked


class _BestSnapshots:
    """Keeps one snapshot per tracked validation metric, each overwritten whenever its metric improves."""

    def __init__(self, manager: TrainingCheckpointManager, model: torch.nn.Module, tracked: Mapping[str, str]) -> None:
        self.manager, self.model, self.tracked = manager, model, dict(tracked)
        self.best = {name: manager.snapshot_metrics(name).get(metric, math.inf) for name, metric in self.tracked.items()}
        self.last_validation: dict[str, float] = {}

    def update(self, step: int, metrics: Mapping[str, float]) -> None:
        self.last_validation = {name: float(value) for name, value in metrics.items()}
        for name, metric in self.tracked.items():
            if metric not in metrics:
                raise KeyError(f"The metric {metric!r} of snapshot {name!r} is not a validation metric.")
            value = self.last_validation[metric]
            if value < self.best[name]:
                self.best[name] = value
                self.manager.save_snapshot(name, self.model, step=step, metrics=self.last_validation)
                print(f"New {name} snapshot: {metric}={value:.4f} at update {step}.")


def _supervision_identity(model: torch.nn.Module) -> dict[str, Any]:
    """The weighting profile and its fixed normalizer; absent for unweighted runs so their checkpoints still resume."""
    identity = getattr(model, "supervision_identity", lambda: None)()
    return {} if identity is None else {"supervision_weighting": identity}


def _code_revision(root: Path) -> dict[str, Any]:
    """Commit, whether the tree differs from it (tracked diff hash, changed paths) and the launcher's recorded sha, if any."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), *arguments], capture_output=True, text=True, timeout=60, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout

    status, diff = git("status", "--porcelain"), git("diff", "HEAD")
    commit = (git("rev-parse", "HEAD") or "").strip() or None
    return {
        "commit": commit, "launcher_git_sha": os.environ.get("OPEN_BADGER_GIT_SHA"),
        "dirty": None if status is None else bool(status.strip()),
        "tracked_diff_sha256": None if diff is None else hashlib.sha256(diff.encode()).hexdigest(),
        "changed_paths": [] if not status else [line[3:] for line in status.splitlines()][:200],
    }


def _composition(records: Mapping[int, Mapping[str, Any]], episodes: Any) -> dict[str, Any]:
    """Episode counts of a set of episodes by task, source and outcome."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for episode in episodes:
        record = records[int(episode)]
        counts[(str(record["task"]), str(record["source"]), "success" if record["success"] else "failure")] += 1
    by_task: dict[str, dict[str, int]] = {}
    for (task, source, outcome), count in sorted(counts.items()):
        by_task.setdefault(task, {})[f"{source}/{outcome}"] = count
    return {"episodes": sum(counts.values()), "by_task": by_task}


def _run_manifest(
    model_config: Mapping[str, Any], data_config: Mapping[str, Any], model: torch.nn.Module, dataset: Dataset,
    validation_sets: Mapping[str, Dataset] | None, *, max_updates: int, repository_root: Path,
) -> dict[str, Any]:
    """Everything needed to reproduce a run and describe it in a report, as one JSON-serializable mapping."""
    source = data_config["source"]
    records = load_episode_records(source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH)
    resolved = dict((data_config.get("validation") or {}).get("resolved_episodes") or {})
    train_episodes = source.get("episodes")
    if train_episodes is None:
        train_episodes = [e for e in records if e not in {x for group in resolved.values() for x in group}]
    parameters = {
        "total": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "by_module": {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()},
    }
    anchors: dict[str, Any] = {"train": len(dataset), "validation": {n: len(d) for n, d in (validation_sets or {}).items()}}
    if hasattr(dataset, "anchor_table"):
        tasks, _ = dataset.anchor_table()
        names = list((model_config.get("input", {}) or {}).get("task_names") or [])
        anchors["train_by_task"] = {names[int(t)]: int((tasks == t).sum()) for t in torch.unique(tasks)}
    supervision = getattr(model, "supervision_identity", lambda: None)()
    return {
        "code": _code_revision(repository_root),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "argv": sys.argv},
        "model_config": model_config, "data_config": data_config,
        "return_config": dataset.config.to_dict() if isinstance(dataset, ReturnLabeledDataset) else None,
        "supervision_weighting": supervision, "max_updates": max_updates, "parameters": parameters,
        "normalization": {name: tensor.detach().cpu().tolist() for name, tensor in model.named_buffers() if name.endswith(("_q01", "_q99"))},
        "anchors": anchors,
        "dataset": {
            "train": {**_composition(records, train_episodes), "episode_ids": sorted(int(e) for e in train_episodes)},
            "validation": {name: {**_composition(records, eps), "episode_ids": sorted(int(e) for e in eps)} for name, eps in resolved.items()},
            "test_episodes": _test_episodes(data_config),
        },
    }


def _write_run_manifest(directory: Path, *args: Any, **kwargs: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    path.write_text(json.dumps(_run_manifest(*args, **kwargs), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def _configure_supervision(model: torch.nn.Module, dataset: Dataset) -> None:
    """Fix the weight normalizer of a weighted critic from the training anchors and print the weighting."""
    if getattr(model, "supervision", None) is None:
        return
    tasks, frames = dataset.anchor_table()
    normalizer = model.configure_supervision(tasks, frames)
    print("Supervision weighting (the same task weights apply to human and autonomous episodes):")
    for line in model.supervision.summary(tasks, frames, normalizer):
        print(f"  {line}")


def _create_training_logger(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    metadata: DatasetMetadata,
    *,
    model_name: str,
    max_updates: int,
    start_update: int,
) -> tuple[ExperimentLogger, int]:
    model_training = model_config.get("training", {}) or {}
    logging_config = dict(model_training.get("logging", {}) or {})
    if args.log_every_steps is not None:
        logging_config["every_steps"] = args.log_every_steps
    if args.tensorboard is not None:
        tensorboard_config = dict(logging_config.get("tensorboard", {}) or {})
        tensorboard_config["enabled"] = args.tensorboard
        logging_config["tensorboard"] = tensorboard_config
    if args.tensorboard_dir is not None:
        tensorboard_config = dict(logging_config.get("tensorboard", {}) or {})
        tensorboard_config.update(enabled=True, log_dir=str(args.tensorboard_dir))
        logging_config["tensorboard"] = tensorboard_config
    if args.wandb is not None:
        wandb_config = dict(logging_config.get("wandb", {}) or {})
        wandb_config["enabled"] = args.wandb
        logging_config["wandb"] = wandb_config
    wandb_overrides = {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "run_name": args.wandb_run_name,
        "mode": args.wandb_mode,
        "run_id": args.wandb_run_id,
        "group": args.wandb_group,
    }
    if any(value is not None for value in wandb_overrides.values()):
        wandb_config = dict(logging_config.get("wandb", {}) or {})
        wandb_config.update(
            {key: value for key, value in wandb_overrides.items() if value is not None}
        )
        wandb_config["enabled"] = True
        logging_config["wandb"] = wandb_config

    log_every_steps = int(logging_config.get("every_steps", 10))
    if log_every_steps < 1:
        raise ValueError("training.logging.every_steps must be positive.")
    run_name = default_run_name(model_name, metadata.dataset_id)
    logger = ExperimentLogger(
        logging_config,
        {
            "model": model_config,
            "data": data_config,
            "dataset": {
                "id": metadata.dataset_id,
                "revision": metadata.revision,
                "frames": metadata.total_frames,
                "episodes": metadata.total_episodes,
            },
            "training": {
                "max_updates": max_updates,
                "start_update": start_update,
                "gradient_accumulation_steps": int(
                    model_training.get("gradient_accumulation_steps", 1)
                ),
                "batch_size": int(data_config.get("loader", {}).get("batch_size", 1)),
            },
        },
        repository_root=Path(__file__).resolve().parents[1],
        default_run_name=run_name,
    )
    return logger, log_every_steps


def _resolve_max_updates(
    args: argparse.Namespace,
    model_training: Mapping[str, Any],
    *,
    batches_per_epoch: int,
    gradient_accumulation_steps: int,
) -> int:
    """Total optimizer updates: --max-updates, else --epochs, else config epochs, else max_steps."""
    epochs = args.epochs if args.epochs is not None else model_training.get("epochs")
    if args.max_steps is not None:
        max_updates = args.max_steps
    elif epochs is not None:
        if float(epochs) <= 0:
            raise ValueError("epochs must be positive.")
        # An update consumes `gradient_accumulation_steps` batches.
        max_updates = math.ceil(float(epochs) * batches_per_epoch / gradient_accumulation_steps)
    elif model_training.get("max_steps") is not None:
        max_updates = int(model_training["max_steps"])
    else:
        raise ValueError(
            "Set --max-updates, --epochs, training.epochs or training.max_steps."
        )
    if max_updates < 1:
        raise ValueError("The number of training updates must be positive.")
    return max_updates


def _run_training(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    metadata: DatasetMetadata,
    batches: DataLoader,
    model: torch.nn.Module,
    *,
    shuffle_seed: int,
    validation_sets: Mapping[str, Dataset] | None = None,
) -> None:
    model_training = model_config.get("training", {}) or {}
    optimizer_config = (model_config.get("finetuning", {}) or {}).get("optimizer", {}) or {}
    optimizer = build_optimizer(model, model_config)
    max_updates = _resolve_max_updates(
        args,
        model_training,
        batches_per_epoch=len(batches),
        gradient_accumulation_steps=int(model_training.get("gradient_accumulation_steps", 1)),
    )
    print(f"Training for {max_updates} updates ({len(batches)} batches per epoch).")
    print(f"Training samples: {len(batches.dataset)}.")

    model_name = str((model_config.get("model", {}) or {}).get("name", "model"))
    checkpoint_manager, start_update, save_every_steps = _prepare_checkpointing(
        args,
        model_config,
        data_config,
        metadata,
        model,
        optimizer,
        max_updates=max_updates,
        num_samples=len(batches.dataset),
        value_identity=(
            batches.dataset.config.to_dict()
            if isinstance(batches.dataset, ReturnLabeledDataset)
            else None
        ),
    )
    if start_update == 0:
        manifest = _write_run_manifest(
            checkpoint_manager.directory, model_config, data_config, model, batches.dataset, validation_sets,
            max_updates=max_updates, repository_root=Path(__file__).resolve().parents[1],
        )
        print(f"Run manifest: {manifest}")
    logger, log_every_steps = _create_training_logger(
        args,
        model_config,
        data_config,
        metadata,
        model_name=model_name,
        max_updates=max_updates,
        start_update=start_update,
    )
    lr_schedule = build_lr_schedule(
        (model_config.get("finetuning", {}) or {}).get("scheduler", {}) or {},
        max_steps=max_updates,
        peak_lr=max(group.get("initial_lr", group["lr"]) for group in optimizer.param_groups),
    )
    validate = None
    validate_every = int((model_training.get("validation", {}) or {}).get("every_steps") or 0)
    checkpointing = model_training.get("checkpointing", {}) or {}
    tracked = _tracked_snapshots(checkpointing)
    if tracked and not (validation_sets and validate_every > 0):
        raise ValueError("training.checkpointing.best_metric needs validation sets and validation.every_steps.")
    if validation_sets and validate_every > 0:
        device = model_config.get("runtime", {}).get("device")
        loader_config = {
            **(data_config.get("loader", {}) or {}),
            "shuffle": False,
            "persistent_workers": False,
            "drop_last": False,
        }
        validation_loaders = {
            name: build_training_dataloader(dataset, {"loader": loader_config})
            for name, dataset in validation_sets.items()
        }
        pools = (data_config.get("validation") or {}).get("pools")
        validate = lambda: phase_ratios(evaluate(model, validation_loaders, device=device, pools=pools))  # noqa: E731
        print(
            "Validation every "
            f"{validate_every} updates on {sum(len(d) for d in validation_sets.values())} frames: "
            + ", ".join(
                f"{name}={len(d)}" for name, d in validation_sets.items()
            )
        )
    after_validate = None
    snapshots = _BestSnapshots(checkpoint_manager, model, tracked) if tracked else None
    if snapshots is not None:
        after_validate = snapshots.update

    try:
        result = train(
            model,
            batches,
            optimizer,
            max_steps=max_updates,
            gradient_accumulation_steps=int(
                model_training.get("gradient_accumulation_steps", 1)
            ),
            max_grad_norm=optimizer_config.get("grad_clip_norm"),
            device=model_config.get("runtime", {}).get("device"),
            log_every_steps=log_every_steps,
            metric_logger=_ValidationFilingLogger(logger),
            start_step=start_update,
            checkpoint_every_steps=save_every_steps,
            checkpoint_callback=lambda update: checkpoint_manager.save(
                model, optimizer, step=update
            ),
            shuffle_seed=shuffle_seed,
            validate=validate,
            validate_every_steps=validate_every if validate else None,
            lr_schedule=lr_schedule,
            after_validate=after_validate,
        )
        if snapshots is not None:
            checkpoint_manager.save_snapshot("final", model, step=result.steps, metrics=snapshots.last_validation)
    finally:
        logger.close()
    print(f"Training complete: updates={result.steps}, loss={result.loss:.6f}")
    for name, value in result.metrics.items():
        print(f"  {name}: {value:.6f}")


def main() -> None:
    args = _build_parser().parse_args()
    model_config, data_config, dataset, metadata, validation_sets = _prepare_training_data(args)
    _apply_loader_overrides(args, data_config)
    model = build_model(
        model_config,
        dataset_metadata=metadata,
        native_metadata=dataset.meta,
    )
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The model registry must return a torch.nn.Module.")
    _configure_supervision(model, dataset)

    print(
        f"Dataset: {metadata.dataset_id} @ {metadata.revision}; "
        f"{metadata.total_frames} frames, {metadata.total_episodes} episodes"
    )
    _print_parameter_summary(model)

    shuffle_seed = int((model_config.get("training", {}) or {}).get("seed") or 0)
    batches = build_training_dataloader(dataset, data_config, seed=shuffle_seed)
    if args.vla_smoke_test:
        _run_vla_smoke_test(model, batches)
        return
    if args.vla_inference_smoke_test:
        _run_vla_inference_smoke_test(model, batches)
        return

    _run_training(
        args,
        model_config,
        data_config,
        metadata,
        batches,
        model,
        shuffle_seed=shuffle_seed,
        validation_sets=validation_sets,
    )


if __name__ == "__main__":
    main()
