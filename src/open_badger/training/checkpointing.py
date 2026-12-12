"""Local, resumable checkpoints for model training, and the run manifest: resolved configs, data composition, parameters,
normalization and code revision of a run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import Dataset

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    DatasetMetadata,
    ReturnLabeledDataset,
    load_episode_records,
)
from open_badger.training.datasets import held_out_test_episodes, selected_episodes


_CHECKPOINT_NAME = re.compile(r"checkpoint-\d{8}(?:-[0-9a-f]{8})?$")


class TrainingCheckpointManager:
    """Persist strategy-specific safe-tensor weights and optimizer/RNG state."""

    def __init__(
        self,
        directory: str | Path,
        *,
        keep_last_n: int,
        identity: Mapping[str, Any],
    ) -> None:
        if keep_last_n < 1:
            raise ValueError("keep_last_n must be positive.")
        self.directory = Path(directory).expanduser().resolve()
        self.keep_last_n = keep_last_n
        self.identity = dict(identity)

    def save(self, model: nn.Module, optimizer: Optimizer, *, step: int) -> Path:
        """Write a rolling checkpoint at ``step`` (weights, optimizer and RNG state, metadata) and prune old ones."""
        if step < 1:
            raise ValueError("Checkpoint step must be positive.")
        self.directory.mkdir(parents=True, exist_ok=True)
        checkpoint_name = f"checkpoint-{step:08d}"
        checkpoint_path = self.directory / checkpoint_name
        if checkpoint_path.exists():
            suffix = f"{time.time_ns() & 0xFFFFFFFF:08x}"
            checkpoint_name = f"{checkpoint_name}-{suffix}"
            checkpoint_path = self.directory / checkpoint_name
            if checkpoint_path.exists():
                raise FileExistsError(f"Checkpoint already exists: {checkpoint_path}")

        artifact_method = getattr(model, "training_checkpoint_artifact", None)
        if callable(artifact_method):
            artifact_name, state = artifact_method()
        else:
            artifact_name, state = "model.safetensors", dict(model.state_dict())
        if Path(artifact_name).name != artifact_name or not artifact_name.endswith(".safetensors"):
            raise ValueError(f"Invalid safe-tensor checkpoint filename: {artifact_name!r}.")
        if not state or not all(torch.is_tensor(value) for value in state.values()):
            raise TypeError("Checkpoint model state must contain only tensors.")

        temporary_path = Path(
            tempfile.mkdtemp(prefix=f".{checkpoint_name}-", dir=self.directory)
        )
        # dettach from vram and store tensors in system mem before safely writing to cold storage
        try:
            safe_state = {
                name: tensor.detach().to(device="cpu").contiguous().clone()
                for name, tensor in state.items()
            }
            save_file(safe_state, str(temporary_path / artifact_name))
            torch.save(
                {
                    "optimizer_state_dict": optimizer.state_dict(),
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                    ),
                },
                temporary_path / "training_state.pt",
            )
            (temporary_path / "metadata.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "step": step,
                        "artifact": artifact_name,
                        "identity": self.identity,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary_path.replace(checkpoint_path)
        finally:
            if temporary_path.exists():
                shutil.rmtree(temporary_path)

        latest_temp = self.directory / "latest.json.tmp"
        latest_temp.write_text(
            json.dumps({"checkpoint": checkpoint_name}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        latest_temp.replace(self.directory / "latest.json")
        self._prune_checkpoints()
        return checkpoint_path

    def save_snapshot(
        self, name: str, model: nn.Module, *, step: int, metrics: Mapping[str, float] | None = None
    ) -> Path:
        """Write the model weights alone to ``<directory>/<name>``, replacing any earlier snapshot.

        Outside the rolling ``keep_last_n`` set, so it is never pruned. The layout matches a
        regular checkpoint minus the optimizer state, so the same loading code reads it.
        """
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or _CHECKPOINT_NAME.fullmatch(name):
            raise ValueError(f"Invalid snapshot name: {name!r}.")
        self.directory.mkdir(parents=True, exist_ok=True)
        artifact_method = getattr(model, "training_checkpoint_artifact", None)
        if callable(artifact_method):
            artifact_name, state = artifact_method()
        else:
            artifact_name, state = "model.safetensors", dict(model.state_dict())
        temporary_path = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.directory))
        # mkdtemp is owner-only; a container run as root would lock the host user out of the snapshot.
        temporary_path.chmod(0o755)
        try:
            save_file(
                {k: v.detach().to(device="cpu").contiguous().clone() for k, v in state.items()},
                str(temporary_path / artifact_name),
            )
            (temporary_path / "metadata.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "step": step,
                        "artifact": artifact_name,
                        "identity": self.identity,
                        "metrics": dict(metrics or {}),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            target = self.directory / name
            if target.exists():
                shutil.rmtree(target)
            temporary_path.replace(target)
        finally:
            if temporary_path.exists():
                shutil.rmtree(temporary_path)
        return target

    def snapshot_metrics(self, name: str) -> dict[str, float]:
        """Metrics recorded with an existing snapshot, or an empty mapping."""
        path = self.directory / name / "metadata.json"
        if not path.is_file():
            return {}
        return dict(json.loads(path.read_text(encoding="utf-8")).get("metrics", {}))

    def load(
        self,
        checkpoint: str | Path,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> int:
        """Restore a checkpoint into ``model`` and ``optimizer`` after checking its identity; returns its metadata."""
        checkpoint_path = self._resolve_checkpoint(checkpoint)
        metadata = json.loads((checkpoint_path / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("format_version") != 1:
            raise ValueError("Unsupported training checkpoint format.")
        self._validate_identity(metadata.get("identity", {}))

        artifact_name = str(metadata["artifact"])
        artifact_path = checkpoint_path / artifact_name
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Model checkpoint artifact is missing: {artifact_path}")
        model_state = load_file(str(artifact_path), device="cpu")
        load_artifact = getattr(model, "load_training_checkpoint_artifact", None)
        if callable(load_artifact):
            load_artifact(artifact_name, model_state)
        else:
            if artifact_name != "model.safetensors":
                raise ValueError(
                    f"Model does not support checkpoint artifact {artifact_name!r}."
                )
            model.load_state_dict(model_state, strict=True)

        training_state = torch.load(
            checkpoint_path / "training_state.pt",
            map_location="cpu",
            weights_only=True,
        )
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
        torch.set_rng_state(training_state["cpu_rng_state"])
        cuda_rng_states = training_state.get("cuda_rng_states", [])
        if cuda_rng_states:
            if not torch.cuda.is_available():
                warnings.warn(
                    "Checkpoint contains CUDA RNG state but CUDA is unavailable; "
                    "continuing with the current device RNG.",
                    stacklevel=2,
                )
            elif len(cuda_rng_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_rng_states)
            else:
                warnings.warn(
                    "CUDA device count differs from the checkpoint; restoring RNG state "
                    "for the current device only.",
                    stacklevel=2,
                )
                torch.cuda.set_rng_state(
                    cuda_rng_states[0], device=torch.cuda.current_device()
                )

        step = metadata.get("step")
        if not isinstance(step, int) or step < 1:
            raise ValueError("Checkpoint metadata has an invalid training update count.")
        return step

    def _resolve_checkpoint(self, checkpoint: str | Path) -> Path:
        if str(checkpoint) == "latest":
            latest_file = self.directory / "latest.json"
            if not latest_file.is_file():
                raise FileNotFoundError(f"No latest checkpoint exists in {self.directory}.")
            checkpoint_name = json.loads(latest_file.read_text(encoding="utf-8")).get("checkpoint")
            if not isinstance(checkpoint_name, str) or not _CHECKPOINT_NAME.fullmatch(checkpoint_name):
                raise ValueError(f"Invalid latest checkpoint pointer in {latest_file}.")
            checkpoint_path = self.directory / checkpoint_name
        else:
            checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"Training checkpoint directory does not exist: {checkpoint_path}")
        return checkpoint_path

    def _validate_identity(self, identity: Any) -> None:
        if not isinstance(identity, Mapping):
            raise TypeError("Checkpoint identity must be a mapping.")
        mismatches = {
            key: (identity.get(key), expected)
            for key, expected in self.identity.items()
            if identity.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Checkpoint does not match this run configuration: {mismatches}.")

    def _prune_checkpoints(self) -> None:
        # Newest = highest training step, not latest modification time: restored or synced
        # checkpoints (for example after a spot restart) get arbitrary timestamps.
        checkpoints = sorted(
            (
                path
                for path in self.directory.iterdir()
                if path.is_dir() and _CHECKPOINT_NAME.fullmatch(path.name)
            ),
            key=lambda path: (int(path.name.split("-")[1]), path.stat().st_mtime_ns),
            reverse=True,
        )
        for old_checkpoint in checkpoints[self.keep_last_n :]:
            shutil.rmtree(old_checkpoint)


def resolve_resume(
    resume_from: str | None,
    checkpoint_manager: TrainingCheckpointManager,
) -> str | None:
    """Turn 'auto' into 'latest' when a checkpoint exists, else None (fresh start)."""
    if resume_from != "auto":
        return resume_from
    return "latest" if (checkpoint_manager.directory / "latest.json").is_file() else None

def prepare_checkpointing(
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
    """Checkpoint manager, run identity and resume target of a training run."""
    model_training = model_config.get("training", {}) or {}
    checkpointing_config = dict(model_training.get("checkpointing", {}) or {})
    save_every_steps = int(checkpointing_config.get("save_every_steps", 1000))
    keep_last_n = int(checkpointing_config.get("keep_last_n", 3))
    if save_every_steps < 1:
        raise ValueError("training.checkpointing.save_every_steps must be positive.")
    if keep_last_n < 1:
        raise ValueError("training.checkpointing.keep_last_n must be positive.")

    repository_root = Path(__file__).resolve().parents[3]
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
    strategy_name = str(finetuning.get("selected_strategy", "full_finetune"))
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
            "episodes": selected_episodes(data_config),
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
            **supervision_identity(model),
        },
    )
    resume_from = (
        args.resume_from
        if args.resume_from is not None
        else checkpointing_config.get("resume_from")
    )
    resume_from = resolve_resume(resume_from, checkpoint_manager)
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

def tracked_snapshots(checkpointing: Mapping[str, Any]) -> dict[str, str]:
    """Snapshot name -> validation metric (lower is better): ``best_metric`` is ``best``; ``extra_best_metrics`` adds more."""
    tracked: dict[str, str] = {}
    if checkpointing.get("best_metric"):
        tracked["best"] = str(checkpointing["best_metric"])
    for name, metric in (checkpointing.get("extra_best_metrics") or {}).items():
        if name in tracked or name == "final":
            raise ValueError(f"training.checkpointing.extra_best_metrics cannot reuse the snapshot name {name!r}.")
        tracked[str(name)] = str(metric)
    return tracked

class BestSnapshots:
    """Keeps one snapshot per tracked validation metric, each overwritten whenever its metric improves."""

    def __init__(self, manager: TrainingCheckpointManager, model: torch.nn.Module, tracked: Mapping[str, str]) -> None:
        self.manager, self.model, self.tracked = manager, model, dict(tracked)
        self.best = {name: manager.snapshot_metrics(name).get(metric, math.inf) for name, metric in self.tracked.items()}
        self.last_validation: dict[str, float] = {}

    def update(self, step: int, metrics: Mapping[str, float]) -> None:
        """Record a validation and overwrite each snapshot whose metric improved; raises for an unknown metric."""
        self.last_validation = {name: float(value) for name, value in metrics.items()}
        for name, metric in self.tracked.items():
            if metric not in metrics:
                raise KeyError(f"The metric {metric!r} of snapshot {name!r} is not a validation metric.")
            value = self.last_validation[metric]
            if value < self.best[name]:
                self.best[name] = value
                self.manager.save_snapshot(name, self.model, step=step, metrics=self.last_validation)
                print(f"New {name} snapshot: {metric}={value:.4f} at update {step}.")

def supervision_identity(model: torch.nn.Module) -> dict[str, Any]:
    """The weighting profile and its fixed normalizer; absent for unweighted runs so their checkpoints still resume."""
    identity = getattr(model, "supervision_identity", lambda: None)()
    return {} if identity is None else {"supervision_weighting": identity}


def code_revision(root: Path) -> dict[str, Any]:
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

def episode_composition(records: Mapping[int, Mapping[str, Any]], episodes: Any) -> dict[str, Any]:
    """Episode counts of a set of episodes by task, source and outcome."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for episode in episodes:
        record = records[int(episode)]
        counts[(str(record["task"]), str(record["source"]), "success" if record["success"] else "failure")] += 1
    by_task: dict[str, dict[str, int]] = {}
    for (task, source, outcome), count in sorted(counts.items()):
        by_task.setdefault(task, {})[f"{source}/{outcome}"] = count
    return {"episodes": sum(counts.values()), "by_task": by_task}

def run_manifest(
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
        "code": code_revision(repository_root),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "argv": sys.argv},
        "model_config": model_config, "data_config": data_config,
        "return_config": dataset.config.to_dict() if isinstance(dataset, ReturnLabeledDataset) else None,
        "supervision_weighting": supervision, "max_updates": max_updates, "parameters": parameters,
        "normalization": {name: tensor.detach().cpu().tolist() for name, tensor in model.named_buffers() if name.endswith(("_q01", "_q99"))},
        "anchors": anchors,
        "dataset": {
            "train": {**episode_composition(records, train_episodes), "episode_ids": sorted(int(e) for e in train_episodes)},
            "validation": {name: {**episode_composition(records, eps), "episode_ids": sorted(int(e) for e in eps)} for name, eps in resolved.items()},
            "test_episodes": held_out_test_episodes(data_config),
        },
    }

def write_run_manifest(directory: Path, *args: Any, **kwargs: Any) -> Path:
    """Write ``run_manifest.json`` into ``directory`` (arguments as for ``run_manifest``)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    path.write_text(json.dumps(run_manifest(*args, **kwargs), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path
