"""Model-agnostic PyTorch training orchestration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import math
import random
import torch
from torch import nn
import yaml
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

from open_badger.data.schema import DatasetMetadata
from open_badger.models.registry import Model, ModelRegistry
from open_badger.logging import MetricLogger


@dataclass(frozen=True)
class TrainingResult:
    """Summary of the most recent training update."""

    steps: int
    loss: float
    metrics: dict[str, float]


def seed_training(seed: int) -> None:
    """Seed Python and PyTorch RNGs before model construction and data iteration."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def build_model(
    config: Mapping[str, Any],
    *,
    dataset_metadata: DatasetMetadata | None = None,
    native_metadata: Any | None = None,
) -> Model:
    """Construct a registered model, inferring feature dimensions when possible."""
    model_config = dict(config)
    if dataset_metadata is not None:
        data_config = dict(model_config.get("data", {}) or {})
        feature_config = dict(data_config.get("features", {}) or {})
        if not feature_config.get("image_keys"):
            feature_config["image_keys"] = list(dataset_metadata.camera_keys)
        action_feature = dataset_metadata.action_feature
        if feature_config.get("action_dim") is None and action_feature and action_feature.shape:
            feature_config["action_dim"] = action_feature.shape[-1]
        state_feature = dataset_metadata.state_feature
        if feature_config.get("state_dim") is None and state_feature and state_feature.shape:
            feature_config["state_dim"] = state_feature.shape[-1]
        data_config["features"] = feature_config
        model_config["data"] = data_config

    model = ModelRegistry.build_from_config(model_config)
    if dataset_metadata is not None:
        model.configure_dataset(dataset_metadata, native_metadata=native_metadata)
    return model


def build_optimizer(model: nn.Module, model_config: Mapping[str, Any]) -> Optimizer:
    """Build the configured AdamW optimizer from model-provided parameter groups."""
    finetuning = model_config.get("finetuning", {}) or {}
    optimizer_config = finetuning.get("optimizer", {}) or {}
    get_parameter_groups = getattr(model, "optimizer_parameter_groups", None)
    if callable(get_parameter_groups):
        parameter_groups = get_parameter_groups()
    else:
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        parameter_groups = [{"params": trainable_parameters}]
    if not parameter_groups or not any(group.get("params") for group in parameter_groups):
        raise ValueError("The model has no trainable parameters.")
    return torch.optim.AdamW(
        parameter_groups,
        lr=float(optimizer_config.get("learning_rate", 1.0e-4)),
        betas=tuple(optimizer_config.get("betas", (0.9, 0.999))),
        eps=float(optimizer_config.get("eps", 1.0e-8)),
        weight_decay=float(optimizer_config.get("weight_decay", 0.0)),
    )


def build_lr_schedule(
    scheduler_config: Mapping[str, Any],
    *,
    max_steps: int,
    peak_lr: float,
) -> Callable[[int], float] | None:
    """Learning-rate multiplier for 1-based update ``step``, or None for a constant rate.

    ``type: cosine``: linear warmup over ``warmup_steps`` to the base rate, then a cosine decay
    over ``decay_steps`` (null: the remaining updates) down to ``decay_learning_rate``, which is
    expressed against ``peak_lr`` (the largest group rate). Every group scales by the same factor.
    Without a ``type`` the rate stays constant, so configs that carry unused scheduler settings
    keep their behavior.
    """
    kind = str(scheduler_config.get("type", "constant")).lower()
    if kind == "constant":
        return None
    if kind != "cosine":
        raise ValueError(f"Unsupported scheduler type {kind!r}; use 'constant' or 'cosine'.")
    warmup = int(scheduler_config.get("warmup_steps", 0))
    if warmup < 0 or peak_lr <= 0:
        raise ValueError("warmup_steps must be non-negative and the base learning rate positive.")
    decay_steps = scheduler_config.get("decay_steps")
    decay = int(decay_steps) if decay_steps is not None else max(max_steps - warmup, 1)
    if decay < 1:
        raise ValueError("decay_steps must be positive.")
    floor = min(max(float(scheduler_config.get("decay_learning_rate", 0.0)) / peak_lr, 0.0), 1.0)

    def factor(step: int) -> float:
        if warmup and step <= warmup:
            return step / warmup
        progress = min(max((step - warmup) / decay, 0.0), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def build_training_dataloader(
    dataset: Dataset,
    data_config: Mapping[str, Any],
    *,
    seed: int = 0,
) -> DataLoader:
    """Wrap a map-style dataset in a standard PyTorch DataLoader from data config.

    Shuffling draws a global permutation of every sample from a dedicated,
    seeded generator, so the order is reproducible and resumable.
    """
    loader_config = data_config.get("loader", {}) or {}
    batch_size = int(loader_config.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("loader.batch_size must be positive.")
    num_workers = int(loader_config.get("num_workers", 0))
    if num_workers < 0:
        raise ValueError("loader.num_workers must be non-negative.")
    persistent_workers = bool(loader_config.get("persistent_workers", False))
    if persistent_workers and num_workers == 0:
        raise ValueError("persistent_workers requires loader.num_workers greater than zero.")
    if len(dataset) < 1:  # type: ignore[arg-type]
        raise ValueError("Cannot build a training loader from an empty dataset.")

    if bool(loader_config.get("shuffle", True)):
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = RandomSampler(dataset, generator=generator)
    else:
        sampler = SequentialSampler(dataset)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=bool(loader_config.get("pin_memory", False)) and torch.cuda.is_available(),
        persistent_workers=persistent_workers,
        drop_last=bool(loader_config.get("drop_last", False)),
    )


def train(
    model: nn.Module,
    batches: Iterable[Mapping[str, Any]],
    optimizer: Optimizer,
    *,
    max_steps: int,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float | None = None,
    device: str | torch.device | None = None,
    log_every_steps: int = 10,
    metric_logger: MetricLogger | None = None,
    start_step: int = 0,
    checkpoint_every_steps: int | None = None,
    checkpoint_callback: Callable[[int], None] | None = None,
    shuffle_seed: int = 0,
    validate: Callable[[], Mapping[str, float]] | None = None,
    validate_every_steps: int | None = None,
    lr_schedule: Callable[[int], float] | None = None,
    after_validate: Callable[[int, Mapping[str, float]], None] | None = None,
) -> TrainingResult:
    """Run training updates over an iterable of already-collated raw batches.

    ``batches`` is cycled until ``max_steps`` updates complete. For a DataLoader
    built by :func:`build_training_dataloader`, epoch ``e`` is shuffled with
    ``shuffle_seed + e`` so resuming from ``start_step`` continues at exactly
    the next unseen batch without loading the skipped samples.

    ``validate`` (called every ``validate_every_steps`` updates and at the end) returns
    metrics that are logged at that step; see :func:`evaluate`. ``lr_schedule`` maps an update
    number to a multiplier of each group's ``initial_lr`` (recorded in the optimizer state, so a
    resumed run scales the original rate, not the already-scheduled one). ``after_validate`` is
    called with the step and the validation metrics.
    """
    if validate is not None and (validate_every_steps is None or validate_every_steps < 1):
        raise ValueError("validate requires a positive validate_every_steps.")
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive.")
    if max_grad_norm is not None and max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive when provided.")
    if log_every_steps < 1:
        raise ValueError("log_every_steps must be positive.")
    if start_step < 0 or start_step >= max_steps:
        raise ValueError("start_step must be non-negative and less than max_steps.")
    if checkpoint_every_steps is not None and checkpoint_every_steps < 1:
        raise ValueError("checkpoint_every_steps must be positive when provided.")

    target_device = (
        torch.device(device)
        if device is not None
        else getattr(model, "device", None)
    )
    model.train()
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    batch_iterator = _batch_stream(
        batches,
        skip_batches=start_step * gradient_accumulation_steps,
        shuffle_seed=shuffle_seed,
    )
    optimizer.zero_grad(set_to_none=True)
    last_loss = 0.0
    last_metrics: dict[str, float] = {}

    for step in range(start_step + 1, max_steps + 1):
        step_started = perf_counter()
        accumulated_loss = 0.0
        metric_sums: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        data_wait = 0.0
        for _ in range(gradient_accumulation_steps):
            wait_started = perf_counter()
            batch = next(batch_iterator)
            data_wait += perf_counter() - wait_started
            batch = _place_batch(model, batch, target_device)
            result = model.training_step(batch)
            if not isinstance(result, Mapping) or "loss" not in result:
                raise TypeError("model.training_step() must return a mapping containing 'loss'.")

            loss = result["loss"]
            if not torch.is_tensor(loss) or loss.numel() != 1:
                raise TypeError("model.training_step()['loss'] must be a scalar tensor.")
            if not bool(torch.isfinite(loss.detach())):
                raise FloatingPointError("Training loss is not finite.")

            (loss / gradient_accumulation_steps).backward()
            accumulated_loss += float(loss.detach().item()) / gradient_accumulation_steps
            metrics = result.get("metrics", {})
            if isinstance(metrics, Mapping):
                for name, value in metrics.items():
                    if torch.is_tensor(value):
                        value = value.detach().item()
                    if isinstance(value, (int, float)):
                        metric_sums[str(name)] = metric_sums.get(str(name), 0.0) + float(value)
                        metric_counts[str(name)] = metric_counts.get(str(name), 0) + 1
        # Averaged over the microbatches that reported each metric (some report only occasionally).
        accumulated_metrics = {name: total / metric_counts[name] for name, total in metric_sums.items()}

        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if lr_schedule is not None:
            multiplier = lr_schedule(step)
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * multiplier
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        last_loss = accumulated_loss
        last_metrics = accumulated_metrics
        if metric_logger is not None and (
            step % log_every_steps == 0 or step == max_steps
        ):
            logged_metrics = {
                "train/loss": last_loss,
                "train/update_time_seconds": perf_counter() - step_started,
                # Time spent waiting for the DataLoader; near update_time_seconds means
                # data loading (video decoding) is the bottleneck, not the GPU.
                "train/data_wait_seconds": data_wait,
                **_gpu_memory_metrics(target_device),
                **{f"train/lr_group{i}": group["lr"] for i, group in enumerate(optimizer.param_groups)},
                **{
                    f"train/{name}": value
                    for name, value in last_metrics.items()
                },
            }
            metric_logger.log_metrics(logged_metrics, step=step)
        if validate is not None and (step % validate_every_steps == 0 or step == max_steps):
            validation_metrics = validate()
            model.train()
            if metric_logger is not None:
                metric_logger.log_metrics(dict(validation_metrics), step=step)
            if after_validate is not None:
                after_validate(step, validation_metrics)
        if checkpoint_callback is not None and (
            step == max_steps
            or (
                checkpoint_every_steps is not None
                and step % checkpoint_every_steps == 0
            )
        ):
            checkpoint_callback(step)

    return TrainingResult(steps=max_steps, loss=last_loss, metrics=last_metrics)


def _batch_stream(
    batches: Iterable[Mapping[str, Any]],
    *,
    skip_batches: int,
    shuffle_seed: int,
) -> Iterator[Mapping[str, Any]]:
    """Cycle ``batches`` indefinitely, starting after ``skip_batches`` batches."""
    if isinstance(batches, DataLoader):
        yield from _dataloader_stream(batches, skip_batches=skip_batches, seed=shuffle_seed)
        return
    while True:
        produced = False
        for batch in batches:
            produced = True
            if skip_batches:
                skip_batches -= 1
                continue
            yield batch
        if not produced:
            raise ValueError("Cannot train from an empty batch iterable.")


def _dataloader_stream(
    loader: DataLoader,
    *,
    skip_batches: int,
    seed: int,
) -> Iterator[Mapping[str, Any]]:
    batches_per_epoch = len(loader)
    if batches_per_epoch < 1:
        raise ValueError("Cannot train from an empty batch iterable.")
    epoch, offset = divmod(skip_batches, batches_per_epoch)
    generator = getattr(loader.sampler, "generator", None)
    if offset and (
        loader.batch_size is None
        or not isinstance(loader.sampler, (RandomSampler, SequentialSampler))
        or (isinstance(loader.sampler, RandomSampler) and generator is None)
    ):
        raise ValueError(
            "Exact mid-epoch resume requires a DataLoader from build_training_dataloader() "
            "(a sequential sampler or a random sampler with a dedicated generator)."
        )
    while True:
        if generator is not None:
            generator.manual_seed(seed + epoch)
        if offset:
            # Rebuild this epoch's sample order from indices alone and load only
            # the samples that remain, so skipped batches are never decoded.
            remaining = list(loader.sampler)[offset * loader.batch_size :]
            yield from DataLoader(
                Subset(loader.dataset, remaining),
                batch_size=loader.batch_size,
                num_workers=loader.num_workers,
                collate_fn=loader.collate_fn,
                pin_memory=loader.pin_memory,
                drop_last=loader.drop_last,
            )
            offset = 0
        else:
            yield from loader
        epoch += 1


def _gpu_memory_metrics(device: torch.device | None) -> dict[str, float]:
    """Peak GPU memory allocated so far (GB); empty without CUDA."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return {}
    return {"train/gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9}


def _place_batch(model: nn.Module, batch: Any, device: torch.device | None) -> Any:
    """Move a batch to the device unless the model's preprocessor does it itself."""
    if device is not None and not getattr(model, "preprocessor_handles_device", False):
        return _move_to_device(batch, device)
    return batch


def _batch_size(batch: Mapping[str, Any]) -> int:
    for value in batch.values():
        if torch.is_tensor(value) and value.ndim > 0:
            return int(value.shape[0])
        if isinstance(value, list):
            return len(value)
    raise ValueError("Cannot infer the batch size from an empty or scalar-only batch.")


def evaluate(
    model: nn.Module,
    groups: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    device: str | torch.device | None = None,
    pools: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, float]:
    """Sample-weighted mean loss and metrics over named validation groups, without gradients.

    Returns ``val/<group>/<name>`` for each group plus pooled ``val/<name>`` over all groups
    (the group level is omitted when there is a single group). ``pools`` maps a name to some
    groups and adds ``val_<pool>/<name>`` pooled over just those. The model is left in the
    mode it was in before the call.
    """
    target_device = torch.device(device) if device is not None else getattr(model, "device", None)
    step = getattr(model, "eval_step", None) or model.training_step
    was_training = model.training
    model.eval()
    totals: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    try:
        with torch.no_grad():
            for group, batches in groups.items():
                totals[group], counts[group] = {}, 0
                for batch in batches:
                    batch = _place_batch(model, batch, target_device)
                    result = step(batch)
                    size = _batch_size(batch)
                    values = {"loss": float(result["loss"].detach().float().item())}
                    for name, value in (result.get("metrics") or {}).items():
                        if torch.is_tensor(value):
                            value = value.detach().float().item()
                        if isinstance(value, (int, float)):
                            values[str(name)] = float(value)
                    for name, value in values.items():
                        totals[group][name] = totals[group].get(name, 0.0) + value * size
                    counts[group] += size
    finally:
        model.train(was_training)

    metrics: dict[str, float] = {}
    pooled: dict[str, float] = {}
    for group, sums in totals.items():
        if counts[group] == 0:
            raise ValueError(f"Validation group {group!r} produced no batches.")
        for name, total in sums.items():
            if len(totals) > 1 or group != "all":
                metrics[f"val/{group}/{name}"] = total / counts[group]
            pooled[name] = pooled.get(name, 0.0) + total
    total_count = sum(counts.values())
    for name, total in pooled.items():
        metrics[f"val/{name}"] = total / total_count
    for pool, members in (pools or {}).items():
        unknown = sorted(set(members) - set(totals))
        if unknown or not members:
            raise ValueError(f"Validation pool {pool!r} names unknown or no groups: {unknown}.")
        size = sum(counts[g] for g in members)
        for name in totals[members[0]]:
            metrics[f"val_{pool}/{name}"] = sum(totals[g][name] for g in members) / size
    return metrics


"""Move batch tensors from system memory to GPU memory"""
def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value
