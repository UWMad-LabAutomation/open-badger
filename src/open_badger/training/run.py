"""Run local OpenBadger training or a one-batch model smoke test."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from open_badger.data import (
    DatasetMetadata,
    ReturnLabeledDataset,
)
from open_badger.logging import ExperimentLogger, default_run_name
from open_badger.models.critics.weighting import phase_ratios
from open_badger.training.checkpointing import (
    BestSnapshots,
    prepare_checkpointing,
    tracked_snapshots,
)
from open_badger.training.datasets import apply_loader_overrides, prepare_training_data
from open_badger.training.loop import (
    build_lr_schedule,
    build_model,
    build_optimizer,
    build_training_dataloader,
    evaluate,
    train,
)
from open_badger.training.manifest import write_run_manifest


def run_vla_smoke_test(model: torch.nn.Module, batches: Any) -> None:
    """One forward pass and loss on the first batch, without a backward pass."""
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

def run_vla_inference_smoke_test(model: torch.nn.Module, batches: Any) -> None:
    """Predict one action chunk from the first batch and check that it is finite."""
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

def print_parameter_summary(model: torch.nn.Module) -> None:
    """Print the total and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    percentage = 0.0 if total == 0 else 100.0 * trainable / total
    print(
        f"Trainable parameters: {trainable:,} / {total:,} "
        f"({percentage:.3f}%)"
    )

def build_parser() -> argparse.ArgumentParser:
    """Parser of every training option of ``scripts/train.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs/training/vla/molmoact2.yaml",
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

# Validation losses worth reading at a glance; the predictive critics report some of these.
HEADLINE_VALIDATION_LOSSES = ("loss_total", "loss_q", "loss_pred", "loss_duration", "loss_outcome")

def file_validation_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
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

class ValidationFilingLogger:
    """Wraps the experiment logger so validation metrics are filed by importance."""

    def __init__(self, logger: ExperimentLogger) -> None:
        self.logger = logger

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Forward ``metrics`` with the validation entries refiled."""
        self.logger.log_metrics(file_validation_metrics(metrics), step=step)

    def close(self) -> None:
        """Close the wrapped logger."""
        self.logger.close()

def configure_supervision(model: torch.nn.Module, dataset: Dataset) -> None:
    """Fix the weight normalizer of a weighted critic from the training anchors and print the weighting."""
    if getattr(model, "supervision", None) is None:
        return
    tasks, frames = dataset.anchor_table()
    normalizer = model.configure_supervision(tasks, frames)
    print("Supervision weighting (the same task weights apply to human and autonomous episodes):")
    for line in model.supervision.summary(tasks, frames, normalizer):
        print(f"  {line}")

def create_training_logger(
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    data_config: Mapping[str, Any],
    metadata: DatasetMetadata,
    *,
    model_name: str,
    max_updates: int,
    start_update: int,
) -> tuple[ExperimentLogger, int]:
    """Console, TensorBoard and W&B logger configured from the job and the CLI."""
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
        repository_root=Path(__file__).resolve().parents[3],
        default_run_name=run_name,
    )
    return logger, log_every_steps

def resolve_max_updates(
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

def run_training(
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
    """Build the optimizer and loaders, run the training loop with validation and snapshots, and close the logger."""
    model_training = model_config.get("training", {}) or {}
    optimizer_config = (model_config.get("finetuning", {}) or {}).get("optimizer", {}) or {}
    optimizer = build_optimizer(model, model_config)
    max_updates = resolve_max_updates(
        args,
        model_training,
        batches_per_epoch=len(batches),
        gradient_accumulation_steps=int(model_training.get("gradient_accumulation_steps", 1)),
    )
    print(f"Training for {max_updates} updates ({len(batches)} batches per epoch).")
    print(f"Training samples: {len(batches.dataset)}.")

    model_name = str((model_config.get("model", {}) or {}).get("name", "model"))
    checkpoint_manager, start_update, save_every_steps = prepare_checkpointing(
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
        manifest = write_run_manifest(
            checkpoint_manager.directory, model_config, data_config, model, batches.dataset, validation_sets,
            max_updates=max_updates, repository_root=Path(__file__).resolve().parents[3],
        )
        print(f"Run manifest: {manifest}")
    logger, log_every_steps = create_training_logger(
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
    tracked = tracked_snapshots(checkpointing)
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
    snapshots = BestSnapshots(checkpoint_manager, model, tracked) if tracked else None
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
            metric_logger=ValidationFilingLogger(logger),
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
    """Entry point of ``scripts/train.py``: a smoke test or a full training run."""
    args = build_parser().parse_args()
    model_config, data_config, dataset, metadata, validation_sets = prepare_training_data(args)
    apply_loader_overrides(args, data_config)
    model = build_model(
        model_config,
        dataset_metadata=metadata,
        native_metadata=dataset.meta,
    )
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The model registry must return a torch.nn.Module.")
    configure_supervision(model, dataset)

    print(
        f"Dataset: {metadata.dataset_id} @ {metadata.revision}; "
        f"{metadata.total_frames} frames, {metadata.total_episodes} episodes"
    )
    print_parameter_summary(model)

    shuffle_seed = int((model_config.get("training", {}) or {}).get("seed") or 0)
    batches = build_training_dataloader(dataset, data_config, seed=shuffle_seed)
    if args.vla_smoke_test:
        run_vla_smoke_test(model, batches)
        return
    if args.vla_inference_smoke_test:
        run_vla_inference_smoke_test(model, batches)
        return

    run_training(
        args,
        model_config,
        data_config,
        metadata,
        batches,
        model,
        shuffle_seed=shuffle_seed,
        validation_sets=validation_sets,
    )
