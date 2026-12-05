"""Episode outcomes, Monte Carlo returns and return-class labels for value critics.

Rewards follow RECAP: every step costs ``step_penalty`` and a failed episode adds a
terminal ``failure_penalty``, so the return from frame ``t`` of an episode with
``T`` frames is ``-step_penalty * (T - 1 - t) - failure_penalty * [failed]``
(undiscounted). Returns are discretized into ``num_bins`` uniform classes over
``[-(max_episode_length * step_penalty + failure_penalty), 0]``; class 0 is the
best return (0) and class ``num_bins - 1`` the worst.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

OUTCOMES_RELATIVE_PATH = Path("meta") / "episode_outcomes.json"


@dataclass(frozen=True)
class ReturnConfig:
    """Reward and discretization hyperparameters shared by labels and the critic."""

    num_bins: int = 201
    step_penalty: float = 1.0
    failure_penalty: float = 600.0
    # Longest episode, in frames, used to size the return range.
    max_episode_length: int = 1

    def __post_init__(self) -> None:
        if self.num_bins < 2:
            raise ValueError("value.num_bins must be at least two.")
        if self.step_penalty <= 0 or self.failure_penalty < 0:
            raise ValueError("value.step_penalty must be positive and failure_penalty >= 0.")
        if self.max_episode_length < 1:
            raise ValueError("value.max_episode_length must be at least one.")

    @classmethod
    def from_mapping(
        cls, value_config: Mapping[str, Any], *, longest_episode: int | None = None
    ) -> ReturnConfig:
        """Build from the model config's ``value`` block.

        A null ``max_episode_length`` falls back to ``longest_episode`` (the longest
        selected episode); the resolved value is what should be recorded in checkpoints.
        """
        max_length = value_config.get("max_episode_length")
        if max_length is None:
            if longest_episode is None:
                raise ValueError("value.max_episode_length is null and no dataset length is known.")
            max_length = longest_episode
        return cls(
            num_bins=int(value_config.get("num_bins", 201)),
            step_penalty=float(value_config.get("step_penalty", 1.0)),
            failure_penalty=float(value_config.get("failure_penalty", 600.0)),
            max_episode_length=int(max_length),
        )

    @property
    def min_return(self) -> float:
        """Most negative return representable by the bin grid."""
        return -(self.max_episode_length * self.step_penalty + self.failure_penalty)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def episode_returns(length: int, success: bool, config: ReturnConfig) -> torch.Tensor:
    """Per-frame undiscounted returns for one episode, shape ``[length]``."""
    if length < 1:
        raise ValueError("Episodes must contain at least one frame.")
    steps_remaining = torch.arange(length - 1, -1, -1, dtype=torch.float64)
    returns = -config.step_penalty * steps_remaining
    if not success:
        returns = returns - config.failure_penalty
    return returns.to(torch.float32)


def returns_to_classes(returns: Any, config: ReturnConfig) -> torch.Tensor:
    """Map returns to bin indices in ``[0, num_bins - 1]`` (0 = return of zero)."""
    values = torch.as_tensor(returns, dtype=torch.float64)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Returns must be finite.")
    fraction = (values / config.min_return).clamp(0.0, 1.0)
    return torch.round(fraction * (config.num_bins - 1)).to(torch.long)


def classes_to_returns(classes: Any, config: ReturnConfig) -> torch.Tensor:
    """Return represented by each bin index (the bin's grid point)."""
    values = torch.as_tensor(classes, dtype=torch.float64)
    return (values / (config.num_bins - 1) * config.min_return).to(torch.float32)


def load_episode_outcomes(path: str | Path) -> dict[int, bool]:
    """Read ``{"episodes": {"<episode_index>": {"success": bool}}}``."""
    outcomes_path = Path(path)
    try:
        document = json.loads(outcomes_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Episode outcomes file not found: {outcomes_path}. Create it with "
            "scripts/prepare_outcomes.py."
        ) from exc
    episodes = document.get("episodes") if isinstance(document, Mapping) else None
    if not isinstance(episodes, Mapping):
        raise ValueError(f"{outcomes_path} must contain an 'episodes' mapping.")
    outcomes: dict[int, bool] = {}
    for key, entry in episodes.items():
        success = entry.get("success") if isinstance(entry, Mapping) else None
        if not isinstance(success, bool):
            raise ValueError(f"Episode {key!r} in {outcomes_path} needs a boolean 'success'.")
        outcomes[int(key)] = success
    return outcomes


def selected_episode_lengths(dataset: Any) -> dict[int, tuple[int, int]]:
    """Map each selected episode to ``(dataset_from_index, length)`` using LeRobot metadata."""
    meta = dataset.meta
    selected = dataset.episodes if dataset.episodes is not None else range(meta.total_episodes)
    lengths = {}
    for episode in selected:
        row = meta.episodes[int(episode)]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        lengths[int(episode)] = (start, end - start)
    return lengths


class ReturnLabeledDataset(Dataset):
    """Attach success, return and return-class labels to a ``LeRobotDataset``.

    Labels are looked up by each frame's absolute ``index`` column, so they stay
    aligned under episode selection, shuffling and DataLoader worker sharding.
    Retrieval itself is untouched: items are exactly the wrapped dataset's items
    plus ``success``, ``return`` and ``return_class``.
    """

    def __init__(
        self,
        dataset: Any,
        outcomes: Mapping[int, bool],
        value_config: Mapping[str, Any],
    ) -> None:
        self.dataset = dataset
        self.meta = dataset.meta
        spans = selected_episode_lengths(dataset)
        missing = sorted(set(spans) - set(outcomes))
        if missing:
            raise ValueError(f"No success/failure outcome for selected episodes: {missing}.")
        self.config = ReturnConfig.from_mapping(
            value_config, longest_episode=max(length for _, length in spans.values())
        )
        too_long = {e: n for e, (_, n) in spans.items() if n > self.config.max_episode_length}
        if too_long:
            raise ValueError(
                f"Episodes {too_long} are longer than value.max_episode_length="
                f"{self.config.max_episode_length}; their returns would be clamped."
            )

        total = int(self.meta.total_frames)
        self._success = torch.zeros(total, dtype=torch.bool)
        self._returns = torch.full((total,), math.nan, dtype=torch.float32)
        for episode, (start, length) in spans.items():
            self._success[start : start + length] = outcomes[episode]
            self._returns[start : start + length] = episode_returns(
                length, outcomes[episode], self.config
            )
        self._classes = torch.full((total,), -1, dtype=torch.long)
        labeled = ~torch.isnan(self._returns)
        self._classes[labeled] = returns_to_classes(self._returns[labeled], self.config)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.dataset[idx]
        frame = int(item["index"])
        item["success"] = self._success[frame]
        item["return"] = self._returns[frame]
        item["return_class"] = self._classes[frame]
        return item
