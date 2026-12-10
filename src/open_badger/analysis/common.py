"""Helpers shared by the analyses: per-task episode plans, JSON output, plotting basics and camera frames."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_badger.data.latents import clip_end_frames
from open_badger.training.sweeps import labeled_length


@dataclass(frozen=True)
class TaskPlan:
    """The episodes of one task and which of them are active at each cached timestep."""

    task: str
    task_id: int
    episodes: tuple[int, ...]
    lengths: tuple[int, ...]
    success: tuple[bool, ...]
    anchor_stride: int
    horizon: int

    @property
    def timesteps(self) -> list[int]:
        """Cached anchor frames up to the longest episode of the task."""
        return list(range(0, max(self.lengths), self.anchor_stride))

    def active(self, frame: int) -> list[int]:
        """Positions (into ``episodes``) of episodes that have a cached clip at ``frame``."""
        return [i for i, length in enumerate(self.lengths) if frame < length]

    def counts(self) -> list[int]:
        """Number of active episodes at each timestep."""
        return [len(self.active(t)) for t in self.timesteps]

    def clip_frames(self, position: int) -> list[int]:
        """Cached clip end frames of the episode at ``position``."""
        return clip_end_frames(self.lengths[position], self.anchor_stride, self.horizon)

def build_task_plans(
    records: Mapping[int, Mapping[str, Any]],
    episodes: Sequence[int],
    tasks: Sequence[str],
    task_names: Sequence[str],
    *,
    anchor_stride: int,
    horizon: int,
) -> list[TaskPlan]:
    """One ``TaskPlan`` per task: its selected episodes, outcomes and labeled lengths."""
    ids = {name: i for i, name in enumerate(task_names)}
    plans = []
    for task in tasks:
        members = sorted(e for e in episodes if records[e]["task"] == task)
        if not members:
            raise ValueError(f"No selected episodes belong to task {task!r}.")
        plans.append(
            TaskPlan(
                task=task,
                task_id=ids.get(task, -1),
                episodes=tuple(members),
                lengths=tuple(labeled_length(records[e]) for e in members),
                success=tuple(bool(records[e]["success"]) for e in members),
                anchor_stride=anchor_stride,
                horizon=horizon,
            )
        )
    return plans

def to_plain(value: Any) -> Any:
    """Convert numpy and torch values (recursively) into JSON-serializable Python values."""
    if isinstance(value, Mapping):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

def write_json(path: Path, document: Any) -> None:
    """Write JSON with NaN/inf as null and numpy scalars as numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(to_plain(document), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


SUCCESS_COLOR, FAILURE_COLOR = "#1b7837", "#b2182b"

def pyplot():
    """``matplotlib.pyplot`` with the Agg backend; raises a clear error when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depends on the image
        raise RuntimeError(
            "Plotting needs matplotlib; rebuild the image (./container.sh build) or run the "
            "`metrics` stage without plots."
        ) from error
    return plt

def save_figure(fig, path: Path, dpi: int) -> Path:
    """Save ``fig`` to ``path`` (creating its folder), close it and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    pyplot().close(fig)
    return path


class DatasetFrames:
    """Camera frames of any episode and frame, decoded from the dataset videos on demand."""

    def __init__(self, data_config: Mapping[str, Any]) -> None:
        from open_badger.data import open_lerobot_dataset

        config = copy.deepcopy(dict(data_config))
        config["source"] = {**config["source"], "episodes": None}
        config["sampling"] = {**(config.get("sampling") or {}), "observation_history_steps": 1, "action_horizon": 0}
        config.pop("latents", None)
        self.dataset = open_lerobot_dataset(config)
        self.keys = list(config["features"]["image_keys"])
        self._cache: dict[tuple[int, int], list[np.ndarray]] = {}

    def __call__(self, episode: int, frame: int) -> list[np.ndarray]:
        if (episode, frame) not in self._cache:
            start = int(self.dataset.meta.episodes[int(episode)]["dataset_from_index"])
            item = self.dataset[start + frame]
            images = []
            for key in self.keys:
                image = item[key]
                image = image[-1] if image.ndim == 4 else image
                images.append((image.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy())
            self._cache[(episode, frame)] = images
        return self._cache[(episode, frame)]


def prepare_device(device: torch.device) -> None:
    """Initialize CUDA before any memory statistics are queried or reset."""
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"distance.device is {device} but CUDA is not available in this process "
            "(check docker's --runtime=nvidia, or pass --device cpu)."
        )
    torch.cuda.init()
    torch.zeros(1, device=device)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation over the finite pairs; NaN with fewer than three of them or no variance."""
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 3 and a[ok].std() > 0 and b[ok].std() > 0 else float("nan")
