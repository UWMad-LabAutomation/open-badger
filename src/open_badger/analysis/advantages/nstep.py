"""Offline n-step advantages of action chunks, and their divergence phases and weights.

An anchor ``t`` of an episode with ``T`` labeled frames owns the action chunk of frames ``t .. t+h-1``
(clipped to ``T``). With step penalty ``c`` and failure penalty ``P`` the return is
``G(t) = -c (T-1-t) - P [failed]``. The n-step advantage is ``A(t) = R + V(t+n) - V(t)`` where

* ``t + n < T-1``: ``R = -c n`` and ``V(t+n)`` is the critic's value at that anchor;
* ``t + n == T-1``: the episode ends exactly at the bootstrap frame, ``R = -c n - P [failed]`` and the terminal value is 0;
* ``t + n > T-1``: a shorter terminal chunk, ``R = -c (T-1-t) - P [failed] = G(t)`` and the terminal value is 0.
"""

from __future__ import annotations

from collections.abc import Mapping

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


def anchor_count(length: int, anchor_stride: int) -> int:
    """Number of anchors of an episode with ``length`` labeled frames."""
    return len(range(0, length, anchor_stride))


