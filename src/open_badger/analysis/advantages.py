"""Offline n-step advantages of action chunks, their divergence phases and weights, and action sampling pools.

An anchor ``t`` of an episode with ``T`` labeled frames owns the action chunk of frames ``t .. t+h-1``
(clipped to ``T``). With step penalty ``c`` and failure penalty ``P`` the return is
``G(t) = -c (T-1-t) - P [failed]``. The n-step advantage is ``A(t) = R + V(t+n) - V(t)`` where

* ``t + n < T-1``: ``R = -c n`` and ``V(t+n)`` is the critic's value at that anchor;
* ``t + n == T-1``: the episode ends exactly at the bootstrap frame, ``R = -c n - P [failed]`` and the terminal value is 0;
* ``t + n > T-1``: a shorter terminal chunk, ``R = -c (T-1-t) - P [failed] = G(t)`` and the terminal value is 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

NONTERMINAL, TERMINAL_EXACT, TERMINAL_SHORT = 0, 1, 2
TERMINAL_KINDS = ("none", "exact", "short")

BEFORE, CROSSING, AFTER, NO_ONSET = 0, 1, 2, 3
CHUNK_PHASES = ("before", "crossing", "after", "no_onset")
DEFAULT_WEIGHTS = {"before": 0.25, "crossing": 1.0, "after": 1.0, "no_onset": 1.0}


def nstep_advantages(
    *,
    episode: np.ndarray,
    frame: np.ndarray,
    length: np.ndarray,
    success: np.ndarray,
    value: np.ndarray,
    n: int,
    anchor_stride: int,
    step_penalty: float,
    failure_penalty: float,
) -> dict[str, np.ndarray]:
    """Advantage of every anchor with its reward sum, current and future value and terminal kind.

    ``value`` is the critic's expected return at each anchor; every anchor of every episode must be
    present so the bootstrap anchor ``t + n`` can be found. ``future_value`` is the value used (0 at a
    terminal); ``predicted_future_value`` is the critic's value at ``t + n`` where such an anchor exists.
    """
    if n < 1 or n % anchor_stride:
        raise ValueError(f"n must be a positive multiple of the anchor stride {anchor_stride}.")
    episode, frame, length = (np.asarray(a, dtype=np.int64) for a in (episode, frame, length))
    failed = ~np.asarray(success, dtype=bool)
    value = np.asarray(value, dtype=np.float64)
    index = {(int(e), int(t)): i for i, (e, t) in enumerate(zip(episode, frame))}
    count = len(frame)
    out = {
        "reward_sum": np.empty(count), "future_value": np.empty(count), "predicted_future_value": np.full(count, np.nan),
        "advantage": np.empty(count), "monte_carlo_return": np.empty(count), "terminal_kind": np.zeros(count, np.int8),
        "reward_steps": np.empty(count, np.int64),
    }
    for i in range(count):
        last = int(length[i]) - 1
        target = int(frame[i]) + n
        penalty = failure_penalty * bool(failed[i])
        out["monte_carlo_return"][i] = -step_penalty * (last - frame[i]) - penalty
        if target < last:
            future = value[index[(int(episode[i]), target)]]
            out["reward_steps"][i] = n
            out["reward_sum"][i] = -step_penalty * n
            out["future_value"][i] = out["predicted_future_value"][i] = future
        else:
            out["terminal_kind"][i] = TERMINAL_EXACT if target == last else TERMINAL_SHORT
            out["reward_steps"][i] = last - frame[i] if target > last else n
            out["reward_sum"][i] = -step_penalty * out["reward_steps"][i] - penalty
            out["future_value"][i] = 0.0
            if (int(episode[i]), target) in index:
                out["predicted_future_value"][i] = value[index[(int(episode[i]), target)]]
        out["advantage"][i] = out["reward_sum"][i] + out["future_value"][i] - value[i]
    return out


def chunk_phase(frame: np.ndarray, length: np.ndarray, horizon: int, onset: np.ndarray) -> np.ndarray:
    """Position of each chunk ``[t, min(t+h, T)-1]`` relative to its task's divergence onset (NaN: none).

    ``before``: the chunk ends before the onset frame; ``crossing``: it contains the onset frame;
    ``after``: it starts after it; ``no_onset``: the task has no established divergence.
    """
    frame = np.asarray(frame, dtype=np.int64)
    end = np.minimum(frame + horizon, np.asarray(length, dtype=np.int64)) - 1
    onset = np.asarray(onset, dtype=np.float64)
    phase = np.full(len(frame), NO_ONSET, np.int8)
    known = ~np.isnan(onset)
    phase[known & (end < onset)] = BEFORE
    phase[known & (frame <= onset) & (end >= onset)] = CROSSING
    phase[known & (frame > onset)] = AFTER
    return phase


def phase_weights(phase: np.ndarray, weights: Mapping[str, float] | None = None) -> np.ndarray:
    """Advantage-conditioning loss weight of each chunk phase."""
    table = {**DEFAULT_WEIGHTS, **(weights or {})}
    unknown = set(table) - set(CHUNK_PHASES)
    if unknown:
        raise ValueError(f"Unknown chunk phases {sorted(unknown)}; expected {CHUNK_PHASES}.")
    return np.array([table[name] for name in CHUNK_PHASES], dtype=np.float64)[np.asarray(phase, dtype=np.int64)]


def labeled_length(record: Mapping[str, object]) -> int:
    """Labeled frames of an episode: up to its first success frame for a success, else every frame."""
    terminal = record.get("first_success_frame")
    return int(terminal) + 1 if record.get("success") and terminal is not None else int(record["length"])  # type: ignore[arg-type]


def anchor_count(length: int, anchor_stride: int) -> int:
    return len(range(0, length, anchor_stride))


@dataclass
class ChunkPool:
    """Recorded chunks to swap in for an anchor's own actions: same task, another episode.

    ``any_frame`` draws uniformly over the task's chunks; ``frame_matched`` draws among the chunks
    whose anchor frame is nearest the anchor's own (equal frame when the pool has one).
    """

    tasks: np.ndarray
    episodes: np.ndarray
    frames: np.ndarray
    seed: int = 0

    def __post_init__(self) -> None:
        self.tasks, self.episodes, self.frames = (np.asarray(a, dtype=np.int64) for a in (self.tasks, self.episodes, self.frames))
        self.rng = np.random.default_rng(self.seed)
        self.by_task = {int(t): np.flatnonzero(self.tasks == t) for t in np.unique(self.tasks)}
        self._frame_cache: dict[tuple[int, int], list[np.ndarray]] = {}

    def _draw(self, pool: np.ndarray, episode: int) -> int | None:
        """A random member of ``pool`` from another episode, None if there is none."""
        for _ in range(16):
            pick = int(pool[self.rng.integers(len(pool))])
            if self.episodes[pick] != episode:
                return pick
        others = pool[self.episodes[pool] != episode]
        return int(others[self.rng.integers(len(others))]) if len(others) else None

    def any_frame(self, tasks: Sequence[int], episodes: Sequence[int]) -> np.ndarray:
        picks = []
        for task, episode in zip(tasks, episodes):
            pool = self.by_task[int(task)]
            pick = self._draw(pool, int(episode))
            picks.append(int(pool[0]) if pick is None else pick)
        return np.array(picks, dtype=np.int64)

    def frame_matched(self, tasks: Sequence[int], frames: Sequence[int], episodes: Sequence[int]) -> np.ndarray:
        picks = []
        for task, frame, episode in zip(tasks, frames, episodes):
            key = (int(task), int(frame))
            if key not in self._frame_cache:
                pool = self.by_task[key[0]]
                gap = np.abs(self.frames[pool] - key[1])
                self._frame_cache[key] = [pool[gap == g] for g in np.unique(gap)]
            for group in self._frame_cache[key]:
                pick = self._draw(group, int(episode))
                if pick is not None:
                    break
            else:
                pick = int(group[0])
            picks.append(pick)
        return np.array(picks, dtype=np.int64)
