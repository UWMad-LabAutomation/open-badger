"""Loading trained critics and iterating their held-out anchors."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from open_badger.config import load_training_config
from open_badger.evaluation.metrics import (
    ActionPool,
)
from open_badger.training.datasets import prepare_training_data
from open_badger.training.loop import build_model
from open_badger.training.run import build_parser


def load_critic(
    config: Path, data_config: Path | None, checkpoint: Path, metadata: Any, native_metadata: Any
) -> tuple[torch.nn.Module, int]:
    """Build the critic a training config describes and load a checkpoint directory into it."""
    model_config, _ = load_training_config(config, data_config_path=data_config)
    model = build_model(model_config, dataset_metadata=metadata, native_metadata=native_metadata)
    info = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    tensors = load_file(str(checkpoint / info["artifact"]), device="cpu")
    model.load_training_checkpoint_artifact(info["artifact"], tensors)
    return model.eval(), int(info["step"])

def load_evaluation(
    config: Path, data_config: Path | None, checkpoint: Path, split: str, batch_size: int | None, workers: int | None
) -> tuple[torch.nn.Module, int, dict[str, Any], dict[str, Any], dict[str, Any], Mapping[str, Any], tuple[Any, Any]]:
    """``(model, step, model_config, data_config, loader_config, groups, (metadata, native_metadata))``."""
    options = ["--config", str(config)] + (["--data-config", str(data_config)] if data_config else [])
    args = build_parser().parse_args(options)
    model_config, data_config_loaded, train_set, metadata, groups = prepare_training_data(args, held_out=split)
    model, step = load_critic(config, data_config, checkpoint, metadata, train_set.meta)
    if not hasattr(model, "reconstructed_return"):
        raise ValueError("The factorized and sensitivity evaluations need a factorized critic (factorized_latent_critic).")
    loader = dict(data_config_loaded.get("loader", {}) or {})
    loader.update(shuffle=False, persistent_workers=False, drop_last=False)
    if batch_size is not None:
        loader["batch_size"] = batch_size
    if workers is not None:
        loader["num_workers"] = workers
        loader["persistent_workers"] = False
    return model, step, model_config, data_config_loaded, loader, groups, (metadata, train_set.meta)

def iterate_batches(groups: Mapping[str, Any], loader: Mapping[str, Any]):
    """Every held-out anchor once, in a fixed order, group by group."""
    for dataset in groups.values():
        yield from DataLoader(
            dataset,
            batch_size=int(loader.get("batch_size", 1)),
            shuffle=False,
            num_workers=int(loader.get("num_workers", 0)),
            pin_memory=bool(loader.get("pin_memory", False)) and torch.cuda.is_available(),
        )

def build_action_pool(groups: Mapping[str, Any], seed: int) -> ActionPool:
    """Action chunks of every held-out anchor, read without touching the latent cache."""
    actions, pads, tasks, episodes = [], [], [], []
    for subset in groups.values():
        for index in subset.indices:
            action, pad, task, episode = subset.dataset.action_chunk(index)
            actions.append(action), pads.append(pad), tasks.append(task), episodes.append(episode)
    return ActionPool(
        torch.stack(actions), torch.stack(pads), torch.tensor(tasks), torch.tensor(episodes), seed=seed
    )

def swapped(batch: Mapping[str, Any], pool: ActionPool) -> dict[str, Any]:
    """The batch with each anchor's actions replaced by another episode's of the same task."""
    action, pad = pool.sample(batch["task_id"], batch["episode_index"])
    return {**batch, "action": action, "action_is_pad": pad}


def loader_options(data_config: Mapping[str, Any], batch_size: int | None, workers: int | None) -> dict[str, Any]:
    """Evaluation loader settings: the data config's loader, unshuffled, with optional batch size and workers."""
    loader = {**(data_config.get("loader", {}) or {}), "shuffle": False, "persistent_workers": False, "drop_last": False}
    if batch_size is not None:
        loader["batch_size"] = batch_size
    if workers is not None:
        loader["num_workers"] = workers
    return loader
