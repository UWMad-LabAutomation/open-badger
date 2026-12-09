"""Evaluation math for value critics: discrimination, offline advantages and action swapping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch


def auroc(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """Probability a random positive outscores a random negative (ties count half); None if one class is missing."""
    scores = np.asarray(scores, dtype=np.float64)
    positives = np.asarray(positives, dtype=bool)
    count = int(positives.sum())
    if count == 0 or count == len(positives):
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start
        while stop + 1 < len(scores) and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    rank_sum = ranks[positives].sum()
    return float((rank_sum - count * (count + 1) / 2.0) / (count * (len(scores) - count)))


def monte_carlo_advantage(returns: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``A = G_t - V(s_t)``."""
    return np.asarray(returns, dtype=np.float64) - np.asarray(values, dtype=np.float64)


def n_step_advantage(
    *,
    episode: np.ndarray,
    frame: np.ndarray,
    length: np.ndarray,
    success: np.ndarray,
    returns: np.ndarray,
    values: np.ndarray,
    n: int,
    anchor_stride: int,
    step_penalty: float,
    failure_penalty: float,
) -> np.ndarray:
    """``A = sum of the next n rewards + V(s_{t+n}) - V(s_t)`` over anchor frames.

    Each step costs ``step_penalty`` and a failed episode's last labeled frame is worth
    ``-failure_penalty``. If the episode ends inside the window the advantage is the full Monte
    Carlo return minus ``V(s_t)``. If ``t + n`` is exactly the last frame the bootstrap is that
    frame's known value, never a prediction. Otherwise ``V`` comes from the anchor at ``t + n``,
    so ``n`` must be a multiple of ``anchor_stride``.
    """
    if n < 1 or n % anchor_stride:
        raise ValueError(f"n must be a positive multiple of the anchor stride {anchor_stride}.")
    episode, frame, length = (np.asarray(a, dtype=np.int64) for a in (episode, frame, length))
    returns, values = np.asarray(returns, np.float64), np.asarray(values, np.float64)
    failed = ~np.asarray(success, dtype=bool)
    index = {(int(e), int(t)): i for i, (e, t) in enumerate(zip(episode, frame))}
    advantage = np.empty(len(frame), dtype=np.float64)
    for i in range(len(frame)):
        last, target = int(length[i]) - 1, int(frame[i]) + n
        if target > last:
            advantage[i] = returns[i] - values[i]
        elif target == last:
            advantage[i] = -n * step_penalty - failure_penalty * failed[i] - values[i]
        else:
            advantage[i] = -n * step_penalty + values[index[(int(episode[i]), target)]] - values[i]
    return advantage


def advantage_summary(advantage: np.ndarray, near_zero: float) -> dict[str, float]:
    """Distribution of an advantage estimate; ``near_zero`` is the half-width of the "no signal" band."""
    advantage = np.asarray(advantage, dtype=np.float64)
    if advantage.size == 0:
        return {}
    quantiles = np.percentile(advantage, [5, 25, 50, 75, 95])
    return {
        "count": float(advantage.size),
        "mean": float(advantage.mean()),
        "std": float(advantage.std()),
        **{f"p{q:02d}": float(v) for q, v in zip((5, 25, 50, 75, 95), quantiles)},
        "positive_fraction": float((advantage > 0).mean()),
        "near_zero_fraction": float((np.abs(advantage) <= near_zero).mean()),
    }


def distribution(values: np.ndarray) -> dict[str, float]:
    """Mean and upper percentiles of a non-negative magnitude."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {"mean": float(values.mean()), "p50": float(p50), "p90": float(p90), "p99": float(p99)}


class ActionPool:
    """Recorded action chunks by task, for swapping an anchor's actions with another episode's."""

    def __init__(
        self,
        actions: torch.Tensor,
        is_pad: torch.Tensor,
        tasks: torch.Tensor,
        episodes: torch.Tensor,
        *,
        seed: int = 0,
    ) -> None:
        self.actions, self.is_pad, self.episodes = actions, is_pad, episodes
        self.by_task = {int(t): torch.nonzero(tasks == t).flatten() for t in torch.unique(tasks)}
        self.generator = torch.Generator().manual_seed(seed)

    def sample(self, tasks: torch.Tensor, episodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One chunk per item from the same task, from a different episode whenever the task has one."""
        picks = []
        for task, episode in zip(tasks.tolist(), episodes.tolist()):
            pool = self.by_task[int(task)]
            others = pool[self.episodes[pool] != episode]
            pool = others if len(others) else pool
            picks.append(int(pool[torch.randint(len(pool), (1,), generator=self.generator)]))
        picks = torch.tensor(picks, dtype=torch.long)
        return self.actions[picks], self.is_pad[picks]


def grouped(values: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Select the same rows of every array."""
    return {name: array[mask] for name, array in values.items()}
