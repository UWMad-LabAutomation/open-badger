"""Exact pairwise mean-absolute distances between cached V-JEPA latents.

For every task and every cached timestep the latents of all episodes still active at that frame are
stacked into an ``[N, d]`` matrix (``d`` = cameras x tokens x channels, nothing pooled or projected)
and ``D[i, j] = mean(|z_i - z_j|)`` is computed exactly in FP32. The ``[N, N, d]`` difference tensor is
never built: ``torch.cdist(p=1)`` reduces over ``d`` inside its kernel, and the tiled fallback only
holds ``row_chunk x col_chunk x feature_chunk`` elements at a time.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_badger.analysis.common import TaskPlan
from open_badger.data.latents import LatentCache

METHODS = ("cdist", "tiled")


def pairwise_mean_l1(
    x: torch.Tensor,
    *,
    method: str = "cdist",
    row_chunk: int = 64,
    col_chunk: int = 64,
    feature_chunk: int = 16384,
) -> torch.Tensor:
    """``[N, N]`` mean absolute differences of the rows of ``x`` (FP32), diagonal set to NaN."""
    if x.ndim != 2:
        raise ValueError("x must be [N, d].")
    x = x.float()
    n, d = x.shape
    if method == "cdist":
        distances = torch.cdist(x, x, p=1.0) / d
    elif method == "tiled":
        distances = torch.zeros(n, n, dtype=torch.float32, device=x.device)
        for i0 in range(0, n, row_chunk):
            a = x[i0 : i0 + row_chunk]
            for j0 in range(i0, n, col_chunk):
                b = x[j0 : j0 + col_chunk]
                total = torch.zeros(a.shape[0], b.shape[0], dtype=torch.float32, device=x.device)
                for f0 in range(0, d, feature_chunk):
                    total += (a[:, None, f0 : f0 + feature_chunk] - b[None, :, f0 : f0 + feature_chunk]).abs().sum(-1)
                block = total / d
                distances[i0 : i0 + a.shape[0], j0 : j0 + b.shape[0]] = block
                distances[j0 : j0 + b.shape[0], i0 : i0 + a.shape[0]] = block.T
    else:
        raise ValueError(f"method must be one of {METHODS}.")
    distances = (distances + distances.T) / 2  # exact symmetry despite summation order
    distances.fill_diagonal_(float("nan"))
    return distances


def float64_corner_error(x: torch.Tensor, distances: torch.Tensor, corner: int = 4) -> float:
    """Largest relative error of the leading ``corner x corner`` block against a float64 recomputation."""
    corner = min(corner, x.shape[0])
    if corner < 2:
        return 0.0
    exact = x[:corner].double()
    worst = 0.0
    for i in range(corner):
        for j in range(corner):
            if i != j:
                reference = (exact[i] - exact[j]).abs().mean().item()
                worst = max(worst, abs(distances[i, j].item() - reference) / max(reference, 1e-30))
    return worst


def estimate_costs(plans: Sequence[TaskPlan], num_elements: int, clip_bytes: int) -> dict[str, Any]:
    """Counts that drive time and storage: clips read, pair-element operations, matrix bytes."""
    clips = pairs = matrix_bytes = observations = timesteps = 0
    for plan in plans:
        for n in plan.counts():
            clips += n
            observations += n
            pairs += n * (n - 1) // 2
            matrix_bytes += n * n * 4
            timesteps += 1
    return {
        "tasks": len(plans),
        "episodes": sum(len(p.episodes) for p in plans),
        "timesteps": timesteps,
        "observations": observations,
        "clips_read": clips,
        "read_bytes": clips * clip_bytes,
        "distinct_pairs": pairs,
        "pair_element_ops": pairs * num_elements,
        "distance_matrix_bytes": matrix_bytes,
    }


class DistanceStore:
    """One ``.npz`` per (task, timestep); existing files are what make a run resumable."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, task: str, frame: int) -> Path:
        """File of one task's distances at ``frame``."""
        return self.root / task / f"t{frame:05d}.npz"

    def is_complete(self, plan: TaskPlan, frame: int) -> bool:
        """Whether distances for ``frame`` are saved; raises if they were computed for other episodes."""
        path = self.path(plan.task, frame)
        if not path.is_file():
            return False
        expected = [plan.episodes[i] for i in plan.active(frame)]
        with np.load(path) as stored:
            if stored["episodes"].tolist() != expected:
                raise ValueError(
                    f"{path} was computed for other episodes than the current selection; "
                    "use another output_root or delete the stale distances."
                )
        return True

    def save(self, plan: TaskPlan, frame: int, distances: np.ndarray, num_elements: int) -> None:
        """Save the distance matrix of the active episodes at ``frame``."""
        positions = plan.active(frame)
        path = self.path(plan.task, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(
                handle,
                distances=distances.astype(np.float32),
                episodes=np.array([plan.episodes[i] for i in positions], dtype=np.int64),
                success=np.array([plan.success[i] for i in positions], dtype=bool),
                episode_lengths=np.array([plan.lengths[i] for i in positions], dtype=np.int64),
                task=np.array(plan.task),
                task_id=np.array(plan.task_id),
                timestep=np.array(frame),
                timestep_index=np.array(frame // plan.anchor_stride),
                num_elements=np.array(num_elements),
            )
        os.replace(partial, path)

    def load(self, task: str, frame: int) -> dict[str, Any]:
        """Every array saved for one task and frame."""
        with np.load(self.path(task, frame)) as stored:
            return {key: stored[key] for key in stored.files}

    def frames(self, task: str) -> list[int]:
        """Frames with saved distances for ``task``."""
        return sorted(int(p.stem[1:]) for p in (self.root / task).glob("t*.npz"))


def load_stack(
    cache: LatentCache, plan: TaskPlan, frame: int, pool: ThreadPoolExecutor
) -> torch.Tensor:
    """BF16 ``[N, d]`` flattened latents of the episodes active at ``frame``."""
    positions = plan.active(frame)

    def read(position: int) -> torch.Tensor:
        clip = cache.read(plan.episodes[position], frame, plan.clip_frames(position))
        return clip.reshape(-1)

    clips = list(pool.map(read, positions))
    return torch.stack(clips)
