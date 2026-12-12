"""Camera frames at the anchors of ``LatentWindowDataset``, for critics that read pixels instead of cached latents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from open_badger.data.latents import anchor_frames
from open_badger.data.returns import (
    ReturnConfig,
    ReturnLabeledDataset,
    effective_episode_lengths,
    selected_episode_lengths,
)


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
