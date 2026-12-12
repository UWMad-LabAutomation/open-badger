"""Frozen V-JEPA latent cache and the anchor-window dataset the latent critic trains on.

The cache holds one clip per (episode, end frame): ``history_steps`` frames spaced
``history_stride`` frames apart and ending at that frame, encoded per camera. An anchor ``t``
reads its history clip (ending at ``t``) and, when it lies inside the episode, its future clip
(ending at ``t + horizon``); on the anchor grid the two are shared between anchors.

At the end of the module: camera frames at the anchors of ``LatentWindowDataset``, for critics that read pixels instead of cached latents.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_badger.data.returns import (
    ReturnConfig,
    ReturnLabeledDataset,
    effective_episode_lengths,
    selected_episode_lengths,
)


CACHE_META = "meta.json"
# Must match for a cache to be reused by a run.
CACHE_KEYS = ("camera_keys", "history_steps", "history_stride", "anchor_stride", "horizon")


def anchor_frames(length: int, anchor_stride: int) -> list[int]:
    """Anchor frames of an episode with ``length`` labeled frames: every ``anchor_stride``-th frame."""
    return list(range(0, length, anchor_stride))


def clip_end_frames(length: int, anchor_stride: int, horizon: int) -> list[int]:
    """End frames of every clip an episode of ``length`` labeled frames needs."""
    anchors = anchor_frames(length, anchor_stride)
    futures = [t + horizon for t in anchors if t + horizon <= length - 1]
    return sorted(set(anchors) | set(futures))


def read_frame_columns(root: str | Path, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Whole-dataset float32 arrays of the given per-frame columns, row ``i`` = frame ``index`` i."""
    import pyarrow.dataset as ds

    table = ds.dataset(Path(root) / "data", format="parquet").to_table(
        columns=["index", *columns]
    )
    order = np.argsort(table.column("index").to_numpy())
    if not np.array_equal(table.column("index").to_numpy()[order], np.arange(len(order))):
        raise ValueError(f"Frame indices under {root} are not contiguous from zero.")
    arrays = {}
    for name in columns:
        column = table.column(name).combine_chunks()
        values = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), -1)
        arrays[name] = np.ascontiguousarray(values[order], dtype=np.float32)
    return arrays


class LatentCache:
    """Read and write per-episode ``[clips, cameras, tokens, dim]`` bfloat16 latent files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        meta_path = self.root / CACHE_META
        if not meta_path.is_file():
            raise FileNotFoundError(f"No latent cache at {self.root} (missing {CACHE_META}).")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Header layout per episode. Files are reopened per read: a kept-open memmap holds a file
        # descriptor, and shuffled loaders touch enough episodes to exhaust the descriptor limit.
        self._layout: dict[int, tuple[int, tuple[int, ...], np.dtype, dict[int, int]]] = {}

    def episode_path(self, episode: int) -> Path:
        """Path of the ``.npy`` file holding one episode's latents."""
        return self.root / f"episode_{episode:06d}.npy"

    def check(self, expected: Mapping[str, Any]) -> None:
        """Raise if the cache was written with other cameras, history, stride or horizon than ``expected``."""
        mismatched = {
            key: (self.meta.get(key), expected[key])
            for key in CACHE_KEYS
            if key in expected and self.meta.get(key) != expected[key]
        }
        if mismatched:
            raise ValueError(f"Latent cache {self.root} was built with other settings: {mismatched}.")

    def read(self, episode: int, end_frame: int, frames: Sequence[int]) -> torch.Tensor:
        """The cached clip ending at ``end_frame``; ``frames`` lists the episode's cached end frames."""
        path = self.episode_path(episode)
        if episode not in self._layout:
            if not path.is_file():
                raise FileNotFoundError(f"Episode {episode} is missing from the latent cache {self.root}.")
            with path.open("rb") as handle:
                read_header = (
                    np.lib.format.read_array_header_1_0
                    if np.lib.format.read_magic(handle) == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = read_header(handle)
                offset = handle.tell()
            if shape[0] != len(frames):
                raise ValueError(f"Cached episode {episode} has {shape[0]} clips, expected {len(frames)}.")
            rows = {frame: row for row, frame in enumerate(frames)}
            self._layout[episode] = (offset, tuple(shape[1:]), dtype, rows)
        offset, clip_shape, dtype, rows = self._layout[episode]
        count = int(np.prod(clip_shape))
        with path.open("rb") as handle:
            handle.seek(offset + rows[end_frame] * count * dtype.itemsize)
            clip = np.fromfile(handle, dtype=dtype, count=count)
        if clip.size != count:
            raise ValueError(f"Cached episode {episode} is truncated.")
        return torch.from_numpy(clip.reshape(clip_shape)).view(torch.bfloat16)

    @staticmethod
    def write_meta(root: str | Path, meta: Mapping[str, Any]) -> None:
        """Write the cache metadata, or check it against an existing file."""
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / CACHE_META
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != dict(meta):
                raise ValueError(f"{path} exists with different settings; use another output directory.")
            return
        path.write_text(json.dumps(dict(meta), indent=2), encoding="utf-8")

    def write_episode(self, episode: int, latents: torch.Tensor) -> None:
        """Write one episode's BF16 latents atomically."""
        path = self.episode_path(episode)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as handle:
            np.save(handle, latents.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy())
        os.replace(partial, path)


class LatentWindowDataset(ReturnLabeledDataset):
    """One item per anchor frame: cached latents, state history, the action chunk and return labels.

    Anchors are every ``anchor_stride``-th labeled frame of each episode. Missing history repeats
    the episode's first frame. Actions past the last labeled frame are marked in
    ``action_is_pad``; ``future_valid`` is false when the future clip ends past it.
    """

    def __init__(
        self,
        dataset: Any,
        outcomes: Mapping[int, bool],
        value_config: Mapping[str, Any],
        *,
        config: ReturnConfig,
        terminal_frames: Mapping[int, int | None] | None,
        records: Mapping[int, Mapping[str, Any]],
        task_names: Sequence[str],
        columns: Mapping[str, np.ndarray],
        cache: LatentCache,
        history_steps: int,
        history_stride: int,
        horizon: int,
        anchor_stride: int,
        load_future: bool = True,
    ) -> None:
        super().__init__(
            dataset, outcomes, value_config, config=config, terminal_frames=terminal_frames
        )
        if history_steps < 1 or history_stride < 1 or horizon < 1 or anchor_stride < 1:
            raise ValueError("History steps and strides, horizon and anchor stride must be positive.")
        self.history_steps = history_steps
        self.history_stride = history_stride
        self.horizon = horizon
        self.anchor_stride = anchor_stride
        self.load_future = load_future
        self.cache = cache
        self._state = columns["observation.state"]
        self._action = columns["action"]
        task_ids = {name: i for i, name in enumerate(task_names)}

        spans = selected_episode_lengths(dataset)
        labeled = effective_episode_lengths(spans, outcomes, terminal_frames)
        self._episodes: dict[int, tuple[int, int, list[int], int]] = {}
        anchors = []
        for episode, (start, _) in sorted(spans.items(), key=lambda item: item[1][0]):
            task = records[episode].get("task")
            if task not in task_ids:
                raise ValueError(f"Episode {episode} has task {task!r}, not in input.task_names.")
            length = labeled[episode]
            frames = clip_end_frames(length, anchor_stride, horizon)
            self._episodes[episode] = (start, length, frames, task_ids[task])
            anchors.extend((episode, t) for t in anchor_frames(length, anchor_stride))
        self._anchors = anchors

    def __len__(self) -> int:
        return len(self._anchors)

    def anchor_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(task ids, anchor frames)`` of every anchor, in dataset order."""
        tasks = [self._episodes[episode][3] for episode, _ in self._anchors]
        return torch.tensor(tasks, dtype=torch.long), torch.tensor([t for _, t in self._anchors], dtype=torch.long)

    def anchor_episodes(self) -> list[int]:
        """Episode of every anchor, in dataset order."""
        return [episode for episode, _ in self._anchors]

    def action_chunk(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """``(actions, is_pad, task_id, episode)`` of an anchor, without reading any latents."""
        episode, t = self._anchors[idx]
        start, length, _, task_id = self._episodes[episode]
        steps = t + np.arange(self.horizon)
        rows = start + np.minimum(steps, length - 1)
        return torch.from_numpy(self._action[rows]), torch.from_numpy(steps > length - 1), task_id, episode

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode, t = self._anchors[idx]
        start, length, frames, task_id = self._episodes[episode]
        frame = start + t
        history = [
            start + max(0, t - k * self.history_stride)
            for k in range(self.history_steps - 1, -1, -1)
        ]
        action, action_is_pad, _, _ = self.action_chunk(idx)
        latents = self.cache.read(episode, t, frames)
        item = {
            "observation.state": torch.from_numpy(self._state[history]),
            "action": action,
            "action_is_pad": action_is_pad,
            "latents": latents,
            "task_id": torch.tensor(task_id),
            "success": self._success[frame],
            "return": self._returns[frame],
            "return_class": self._classes[frame],
            "steps_remaining": torch.tensor(float(length - 1 - t)),
            "episode_length": torch.tensor(length),
            "index": torch.tensor(frame),
            "episode_index": torch.tensor(episode),
            "frame_index": torch.tensor(t),
        }
        if self.load_future:
            valid = t + self.horizon <= length - 1
            item["future_latents"] = (
                self.cache.read(episode, t + self.horizon, frames)
                if valid
                else torch.zeros_like(latents)
            )
            item["future_valid"] = torch.tensor(valid)
        return item


class AnchorFrameDataset(ReturnLabeledDataset):
    """One item per anchor frame: the wrapped LeRobot frame (cameras, state) with its return labels and ids.

    Anchors are every ``anchor_stride``-th labeled frame of each episode, the same frames
    ``LatentWindowDataset`` anchors on, so a critic trained on these frames sees exactly the samples of a latent
    critic with that stride. Items add ``task_id`` (the task's index in ``task_names``), ``episode_index``,
    ``frame_index`` (the anchor within its episode), ``episode_length`` (labeled frames) and ``steps_remaining``.
    """

    def __init__(
        self,
        dataset: Any,
        outcomes: Mapping[int, bool],
        value_config: Mapping[str, Any],
        *,
        config: ReturnConfig,
        terminal_frames: Mapping[int, int | None] | None,
        records: Mapping[int, Mapping[str, Any]],
        task_names: Sequence[str],
        anchor_stride: int,
    ) -> None:
        super().__init__(
            dataset, outcomes, value_config, config=config, terminal_frames=terminal_frames
        )
        if anchor_stride < 1:
            raise ValueError("The anchor stride must be positive.")
        task_ids = {name: i for i, name in enumerate(task_names)}
        spans = selected_episode_lengths(dataset)
        labeled = effective_episode_lengths(spans, outcomes, terminal_frames)
        self._episodes: dict[int, tuple[int, int]] = {}
        anchors: list[tuple[int, int]] = []
        positions: list[int] = []
        offset = 0
        # The wrapped dataset lists the selected episodes' frames in order of absolute index.
        for episode, (start, length) in sorted(spans.items(), key=lambda item: item[1][0]):
            task = records[episode].get("task")
            if task not in task_ids:
                raise ValueError(f"Episode {episode} has task {task!r}, not in input.task_names.")
            self._episodes[episode] = (labeled[episode], task_ids[task])
            for t in anchor_frames(labeled[episode], anchor_stride):
                anchors.append((episode, t))
                positions.append(offset + t)
            offset += length
        self._anchors = anchors
        self._positions = torch.tensor(positions, dtype=torch.long)

    def anchor_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(task ids, anchor frames)`` of every anchor, in dataset order."""
        tasks = [self._episodes[episode][1] for episode, _ in self._anchors]
        return torch.tensor(tasks, dtype=torch.long), torch.tensor([t for _, t in self._anchors], dtype=torch.long)

    def anchor_episodes(self) -> list[int]:
        """Episode of every anchor, in dataset order."""
        return [episode for episode, _ in self._anchors]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        episode, t = self._anchors[idx]
        length, task_id = self._episodes[episode]
        item["task_id"] = torch.tensor(task_id)
        item["episode_index"] = torch.tensor(episode)
        item["frame_index"] = torch.tensor(t)
        item["episode_length"] = torch.tensor(length)
        item["steps_remaining"] = torch.tensor(float(length - 1 - t))
        return item
