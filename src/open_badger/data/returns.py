"""Episode outcomes, Monte Carlo returns and return-class labels for value critics.

Rewards follow RECAP: every step costs ``step_penalty`` and a failed episode adds a
terminal ``failure_penalty``, so the return from frame ``t`` of an episode with
``T`` frames is ``-step_penalty * (T - 1 - t) - failure_penalty * [failed]``
(undiscounted). Returns are discretized into ``num_bins`` uniform classes over
``[-(max_episode_length * step_penalty + failure_penalty), 0]``; class 0 is the
best return (0) and class ``num_bins - 1`` the worst.

The episode provenance filter at the end of the module keeps only episodes from the allowed sources and policies of a
``source_filter`` block.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Mapping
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
        """Settings as a plain dictionary."""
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
            f"Episode outcomes file not found: {outcomes_path}. "
            "badger convert-robocasa writes it."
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


def load_episode_records(path: str | Path) -> dict[int, dict[str, Any]]:
    """Every episode's entry in the outcomes file (``success`` plus any extra fields)."""
    load_episode_outcomes(path)
    episodes = json.loads(Path(path).read_text(encoding="utf-8"))["episodes"]
    return {int(key): dict(entry) for key, entry in episodes.items()}


def effective_episode_lengths(
    spans: Mapping[int, tuple[int, int]],
    outcomes: Mapping[int, bool],
    terminal_frames: Mapping[int, int | None] | None = None,
) -> dict[int, int]:
    """Frames of each episode that receive labels.

    A successful episode with a terminal frame ends there: frames after the task is done have no
    defined return. Failed episodes, and successes without a terminal frame, keep every frame.
    """
    terminals = terminal_frames or {}
    lengths = {}
    for episode, (_, length) in spans.items():
        last = terminals.get(episode)
        if last is not None and outcomes.get(episode, False):
            if not 0 <= last < length:
                raise ValueError(
                    f"Episode {episode}: terminal frame {last} is outside its {length} frames."
                )
            lengths[episode] = int(last) + 1
        else:
            lengths[episode] = length
    return lengths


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


def split_validation_episodes(
    outcomes: Mapping[int, bool],
    candidates: Iterable[int],
    *,
    num_success: int,
    num_failure: int,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    """Hold out whole episodes, stratified by outcome: ``(train, val_success, val_failure)``.

    Stratifying guarantees both outcomes are validated; a purely random split of a dataset
    with few successes can easily hold out none.
    """
    episodes = sorted({int(e) for e in candidates})
    missing = [e for e in episodes if e not in outcomes]
    if missing:
        raise ValueError(f"No success/failure outcome for episodes: {missing}.")
    successes = [e for e in episodes if outcomes[e]]
    failures = [e for e in episodes if not outcomes[e]]
    if num_success > len(successes) or num_failure > len(failures):
        raise ValueError(
            f"Cannot hold out {num_success} successes and {num_failure} failures from "
            f"{len(successes)} successful and {len(failures)} failed episodes."
        )
    rng = random.Random(seed)
    val_success = sorted(rng.sample(successes, num_success))
    val_failure = sorted(rng.sample(failures, num_failure))
    held_out = set(val_success) | set(val_failure)
    train = [e for e in episodes if e not in held_out]
    if not train:
        raise ValueError("The validation split leaves no training episodes.")
    return train, val_success, val_failure


class ReturnLabeledDataset(Dataset):
    """Attach success, return and return-class labels to a ``LeRobotDataset``.

    Labels are looked up by each frame's absolute ``index`` column, so they stay
    aligned under episode selection, shuffling and DataLoader worker sharding.
    Items are exactly the wrapped dataset's items plus ``success``, ``return`` and
    ``return_class``.

    ``terminal_frames`` maps an episode to the frame where it succeeded. A successful episode
    ends there, and its later frames are left out of the dataset.
    """

    def __init__(
        self,
        dataset: Any,
        outcomes: Mapping[int, bool],
        value_config: Mapping[str, Any],
        *,
        config: ReturnConfig | None = None,
        terminal_frames: Mapping[int, int | None] | None = None,
    ) -> None:
        self.dataset = dataset
        self.meta = dataset.meta
        spans = selected_episode_lengths(dataset)
        missing = sorted(set(spans) - set(outcomes))
        if missing:
            raise ValueError(f"No success/failure outcome for selected episodes: {missing}.")
        labeled = effective_episode_lengths(spans, outcomes, terminal_frames)
        # Train and validation wrappers must share one resolved config (same bin grid).
        self.config = config or ReturnConfig.from_mapping(
            value_config, longest_episode=max(labeled.values())
        )
        too_long = {e: n for e, n in labeled.items() if n > self.config.max_episode_length}
        if too_long:
            raise ValueError(
                f"Episodes {too_long} are longer than value.max_episode_length="
                f"{self.config.max_episode_length}; their returns would be clamped."
            )

        total = int(self.meta.total_frames)
        self._success = torch.zeros(total, dtype=torch.bool)
        self._returns = torch.full((total,), math.nan, dtype=torch.float32)
        positions: list[int] = []
        offset = 0
        # The wrapped dataset lists the selected episodes' frames in order of absolute index.
        for episode, (start, length) in sorted(spans.items(), key=lambda item: item[1][0]):
            count = labeled[episode]
            self._success[start : start + count] = outcomes[episode]
            self._returns[start : start + count] = episode_returns(
                count, outcomes[episode], self.config
            )
            positions.extend(range(offset, offset + count))
            offset += length
        self._positions = torch.tensor(positions, dtype=torch.long)
        self._classes = torch.full((total,), -1, dtype=torch.long)
        labeled_frames = ~torch.isnan(self._returns)
        self._classes[labeled_frames] = returns_to_classes(self._returns[labeled_frames], self.config)

    def __len__(self) -> int:
        return len(self._positions)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.dataset[int(self._positions[idx])]
        frame = int(item["index"])
        if self._classes[frame] < 0:
            raise RuntimeError(f"Frame {frame} has no return label; dataset order is misaligned.")
        item["success"] = self._success[frame]
        item["return"] = self._returns[frame]
        item["return_class"] = self._classes[frame]
        return item


KNOWN_SOURCES = ("human", "rollout")


def excluded_episodes(
    records: Mapping[int, Mapping[str, Any]],
    source_filter: Mapping[str, Any] | None,
    episodes: Iterable[int],
) -> set[int]:
    """Episodes of ``episodes`` that the filter removes (empty when no filter is configured)."""
    if not source_filter:
        return set()
    allowed = [str(s) for s in source_filter.get("sources") or []]
    if not allowed:
        raise ValueError("data.source_filter.sources must list at least one allowed source.")
    unknown_allowed = sorted(set(allowed) - set(KNOWN_SOURCES))
    if unknown_allowed:
        raise ValueError(f"data.source_filter.sources has unknown sources {unknown_allowed}.")
    prefixes = tuple(str(p) for p in source_filter.get("policy_prefixes") or ())
    unknown, excluded = [], set()
    for episode in sorted(set(int(e) for e in episodes)):
        record = records.get(episode) or {}
        source, policy = record.get("source"), record.get("policy")
        if source not in KNOWN_SOURCES or not policy:
            unknown.append(episode)
        elif source not in allowed or (prefixes and not str(policy).startswith(prefixes)):
            excluded.add(episode)
    if unknown:
        raise ValueError(
            f"{len(unknown)} episodes have no known source and policy in the outcomes file "
            f"(first: {unknown[:10]}); data.source_filter refuses to guess their provenance."
        )
    return excluded


def episode_sources(records: Mapping[int, Mapping[str, Any]], episodes: Iterable[int]) -> dict[int, str]:
    """The ``source`` (``human`` or ``rollout``) of every episode; an unknown or missing source raises."""
    sources: dict[int, str] = {}
    for episode in sorted(set(int(e) for e in episodes)):
        source = (records.get(episode) or {}).get("source")
        if source not in KNOWN_SOURCES:
            raise ValueError(f"Episode {episode} has no known source ({source!r}); refusing to guess.")
        sources[episode] = source
    return sources
