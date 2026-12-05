"""Run local OpenBadger training or a one-batch model smoke test."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    DatasetMetadata,
    ReturnLabeledDataset,
    load_episode_outcomes,
    open_lerobot_dataset,
)
from open_badger.logging import ExperimentLogger, default_run_name
from open_badger.training.checkpointing import TrainingCheckpointManager
from open_badger.training.training import (
    build_model,
    build_optimizer,
    build_training_dataloader,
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
        help="Target total number of training updates (not epochs).",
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


def _prepare_training_data(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], Dataset, DatasetMetadata]:
    model_config, data_config = load_training_config(args.config, strategy=args.strategy)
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
    if args.image_keys is not None:
        data_config.setdefault("features", {})["image_keys"] = args.image_keys
    if args.normalize_gripper is not None:
        embodiment_config = dict(data_config.get("embodiment", {}) or {})
        embodiment_config["normalize_gripper"] = args.normalize_gripper
        data_config["embodiment"] = embodiment_config

    dataset = open_lerobot_dataset(data_config)
    if len(dataset) == 0:
        raise ValueError("The selected dataset episodes contain no frames.")
    metadata = DatasetMetadata.from_lerobot(dataset)
    value_config = model_config.get("value")
    if value_config:
        # Value critics train on per-frame return classes derived from episode outcomes.
        outcomes_path = source.get("outcomes_path") or Path(dataset.root) / OUTCOMES_RELATIVE_PATH
        dataset = ReturnLabeledDataset(dataset, load_episode_outcomes(outcomes_path), value_config)
    model_config["data"] = data_config
    return model_config, data_config, dataset, metadata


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
            "batch_size": int(data_config.get("loader", {}).get("batch_size", 1)),
            "shuffle": bool(data_config.get("loader", {}).get("shuffle", True)),
            "drop_last": bool(data_config.get("loader", {}).get("drop_last", False)),
            "gradient_accumulation_steps": int(
                model_training.get("gradient_accumulation_steps", 1)
            ),
            "seed": model_training.get("seed"),
            "sampling": dict(data_config.get("sampling", {}) or {}),
            "finetuning": finetuning,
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


def _run_training(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    metadata: DatasetMetadata,
    batches: DataLoader,
    model: torch.nn.Module,
    *,
    shuffle_seed: int,
) -> None:
    model_training = model_config.get("training", {}) or {}
    optimizer_config = (model_config.get("finetuning", {}) or {}).get("optimizer", {}) or {}
    optimizer = build_optimizer(model, model_config)
    max_updates = (
        args.max_steps
        if args.max_steps is not None
        else int(model_training.get("max_steps", 1))
    )
    if max_updates < 1:
        raise ValueError("training.max_steps must be positive.")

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
    logger, log_every_steps = _create_training_logger(
        args,
        model_config,
        data_config,
        metadata,
        model_name=model_name,
        max_updates=max_updates,
        start_update=start_update,
    )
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
            metric_logger=logger,
            start_step=start_update,
            checkpoint_every_steps=save_every_steps,
            checkpoint_callback=lambda update: checkpoint_manager.save(
                model, optimizer, step=update
            ),
            shuffle_seed=shuffle_seed,
        )
    finally:
        logger.close()
    print(f"Training complete: updates={result.steps}, loss={result.loss:.6f}")
    for name, value in result.metrics.items():
        print(f"  {name}: {value:.6f}")


def main() -> None:
    args = _build_parser().parse_args()
    model_config, data_config, dataset, metadata = _prepare_training_data(args)
    _apply_loader_overrides(args, data_config)
    model = build_model(
        model_config,
        dataset_metadata=metadata,
        native_metadata=dataset.meta,
    )
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The model registry must return a torch.nn.Module.")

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
    )


if __name__ == "__main__":
    main()
