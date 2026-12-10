"""Token-level V-JEPA distances: geometry, batched exact L1 distances and the per-timestep driver.

A cached clip is ``[cameras, tokens, channels]`` with tokens ordered (temporal tubelet, row, column)
inside each camera, so the flat token index of camera ``c``, tubelet ``t``, row ``r`` and column ``q``
is ``c * T*R*Q + t * R*Q + r * Q + q``. ``D[k, i, j] = mean_c |z_i[k, c] - z_j[k, c]|`` is computed per
token, never pooled across cameras, tubelets or positions.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_badger.analysis.common import TaskPlan
from open_badger.analysis.divergence.channels import AnalysisOptions, ChannelAnalyzer
from open_badger.data.latents import LatentCache


@dataclass(frozen=True)
class TokenGeometry:
    """Layout of the cached tokens: cameras by tubelets by rows by columns."""
    cameras: tuple[str, ...]
    temporal: int
    rows: int
    cols: int

    @property
    def per_camera(self) -> int:
        """Tokens per camera."""
        return self.temporal * self.rows * self.cols

    @property
    def count(self) -> int:
        """Tokens per observation."""
        return len(self.cameras) * self.per_camera

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any], override: Mapping[str, Any] | None = None) -> TokenGeometry:
        """Geometry from the cache metadata, optionally overridden."""
        override = override or {}
        cameras = tuple(str(c) for c in meta["camera_keys"])
        if override.get("temporal") is not None:
            temporal, rows, cols = int(override["temporal"]), int(override["rows"]), int(override["cols"])
        else:
            temporal = int(meta["history_steps"]) // int(meta["tubelet_size"])
            side_rows = int(meta["image_size"][0]) // int(meta["patch_size"])
            side_cols = int(meta["image_size"][1]) // int(meta["patch_size"])
            rows, cols = side_rows, side_cols
        geometry = cls(cameras, temporal, rows, cols)
        if geometry.per_camera != int(meta["tokens_per_camera"]):
            raise ValueError(
                f"Token grid {temporal}x{rows}x{cols} has {geometry.per_camera} tokens per camera but the cache "
                f"stores {meta['tokens_per_camera']}."
            )
        return geometry

    def locate(self, token: int) -> tuple[int, int, int, int]:
        """Camera, tubelet, row and column of a token index."""
        camera, rest = divmod(int(token), self.per_camera)
        tubelet, rest = divmod(rest, self.rows * self.cols)
        row, col = divmod(rest, self.cols)
        return camera, tubelet, row, col

    def index(self, camera: int, tubelet: int, row: int, col: int) -> int:
        """Token index of a camera, tubelet, row and column."""
        return camera * self.per_camera + tubelet * self.rows * self.cols + row * self.cols + col

    def table(self) -> list[dict[str, int | str]]:
        """One row per token with its camera, tubelet, row and column."""
        rows = []
        for k in range(self.count):
            camera, tubelet, row, col = self.locate(k)
            rows.append({"token": k, "camera": camera, "camera_key": self.cameras[camera], "tubelet": tubelet, "row": row, "col": col})
        return rows

    def group_ids(self) -> np.ndarray:
        """Camera x tubelet group of every token (``cameras * temporal`` groups)."""
        return np.arange(self.count) // (self.rows * self.cols)

    def grids(self, values: np.ndarray) -> np.ndarray:
        """``[..., K]`` -> ``[..., cameras, temporal, rows, cols]``."""
        return values.reshape(*values.shape[:-1], len(self.cameras), self.temporal, self.rows, self.cols)


# ---- distances --------------------------------------------------------------------------------


def disable_reduced_precision() -> None:
    """Keep every float32 operation at full precision (TF32 and reduced-precision reductions off)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def token_distances(
    x: torch.Tensor, tokens: slice, *, method: str = "cdist", block: int = 16, feature_chunk: int = 256
) -> torch.Tensor:
    """``[Tc, N, N]`` float32 ``mean_c |x[i, k, c] - x[j, k, c]|`` for the tokens of ``tokens``.

    ``x`` is the ``[N, K, C]`` latent stack (BF16 is promoted to float32 before subtraction).
    ``cdist`` reduces over channels inside one kernel; ``tiled`` accumulates ``block x block`` pairs
    over ``feature_chunk`` channels at a time.
    """
    a = x[:, tokens, :].float().transpose(0, 1).contiguous()
    t, n, c = a.shape
    if method == "cdist":
        d = torch.cdist(a, a, p=1.0) / c
    elif method == "tiled":
        d = torch.zeros(t, n, n, dtype=torch.float32, device=a.device)
        for i0 in range(0, n, block):
            for j0 in range(i0, n, block):
                total = torch.zeros(t, min(block, n - i0), min(block, n - j0), dtype=torch.float32, device=a.device)
                for f0 in range(0, c, feature_chunk):
                    left = a[:, i0 : i0 + block, None, f0 : f0 + feature_chunk]
                    right = a[:, None, j0 : j0 + block, f0 : f0 + feature_chunk]
                    total += (left - right).abs().sum(-1)
                total = total / c
                d[:, i0 : i0 + total.shape[1], j0 : j0 + total.shape[2]] = total
                d[:, j0 : j0 + total.shape[2], i0 : i0 + total.shape[1]] = total.transpose(1, 2)
    else:
        raise ValueError("method must be 'cdist' or 'tiled'.")
    d = (d + d.transpose(1, 2)) / 2
    d.diagonal(dim1=1, dim2=2).zero_()
    return d


def verification_error(
    x: torch.Tensor, tokens: slice, distances: torch.Tensor, samples: int, generator: torch.Generator
) -> float:
    """Largest relative error of sampled token distances against a float64 recomputation."""
    t, n, _ = distances.shape
    if n < 2 or samples < 1:
        return 0.0
    worst = 0.0
    start = tokens.start or 0
    for _ in range(samples):
        k = int(torch.randint(t, (1,), generator=generator))
        i, j = (int(v) for v in torch.randperm(n, generator=generator)[:2])
        a = x[i, start + k].double()
        b = x[j, start + k].double()
        reference = (a - b).abs().mean().item()
        worst = max(worst, abs(distances[k, i, j].item() - reference) / max(reference, 1e-30))
    return worst


def load_token_stack(cache: LatentCache, plan: TaskPlan, frame: int, pool: ThreadPoolExecutor) -> torch.Tensor:
    """BF16 ``[N, cameras * tokens, C]`` latents of the episodes active at ``frame`` (nothing pooled)."""
    positions = plan.active(frame)

    def read(position: int) -> torch.Tensor:
        clip = cache.read(plan.episodes[position], frame, plan.clip_frames(position))
        return clip.reshape(-1, clip.shape[-1])

    return torch.stack(list(pool.map(read, positions)))


# ---- per-timestep driver ----------------------------------------------------------------------


def analyze_visual_timestep(
    stack: torch.Tensor,
    geometry: TokenGeometry,
    success: np.ndarray,
    keys: torch.Tensor,
    options: AnalysisOptions,
    device: torch.device,
    *,
    scenes: np.ndarray | None,
    halves: np.ndarray | None,
    seed: int,
    method: str,
    verify_samples: int,
    max_relative_error: float,
    timings: dict[str, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Statistics of every token of one task at one timestep, plus the aggregate distance matrices.

    Returns ``(arrays, info)``: ``arrays`` holds the per-token statistics and the float32 matrices
    ``D_all`` (mean over all tokens, i.e. the full-representation distance) and ``D_groups``
    (mean over each camera x tubelet group); ``info`` the verification error and the method used.
    """
    import time

    x = stack.to(device)
    n, k_total, _ = x.shape
    analyzer = ChannelAnalyzer(
        success, keys, options, device, scenes=scenes, halves=halves, seed=seed, channels=k_total
    )
    groups = torch.as_tensor(geometry.group_ids(), device=device)
    group_count = len(geometry.cameras) * geometry.temporal
    sums = torch.zeros(group_count, n, n, dtype=torch.float64, device=device)
    generator = torch.Generator().manual_seed(seed)
    worst = 0.0
    for t0 in range(0, k_total, options.token_chunk):
        sl = slice(t0, min(t0 + options.token_chunk, k_total))
        started = time.monotonic()
        d = token_distances(x, sl, method=method)
        error = verification_error(x, sl, d, verify_samples, generator)
        if error > max_relative_error and method == "cdist":
            d = token_distances(x, sl, method="tiled")
            error = verification_error(x, sl, d, verify_samples, generator)
            method = "tiled"
        if error > max_relative_error:
            raise RuntimeError(
                f"Token distances differ from a float64 recomputation by {error:.2e} (relative), above "
                f"distance.max_relative_error={max_relative_error:g}."
            )
        worst = max(worst, error)
        sums.index_add_(0, groups[sl], d.double())
        if timings is not None:
            timings["distances"] = timings.get("distances", 0.0) + time.monotonic() - started
        started = time.monotonic()
        analyzer.process(d, sl)
        if timings is not None:
            timings["statistics"] = timings.get("statistics", 0.0) + time.monotonic() - started
    arrays = analyzer.finish()
    per_group = torch.bincount(groups.cpu(), minlength=group_count).to(device, torch.float64)
    arrays["D_groups"] = (sums / per_group[:, None, None]).float().cpu().numpy()
    arrays["D_all"] = (sums.sum(0) / k_total).float().cpu().numpy()
    return arrays, {"max_relative_error_vs_float64": worst, "method": method}


# ---- storage ----------------------------------------------------------------------------------


class StatStore:
    """One ``.npz`` per (task, timestep) under ``root``; existing files make a run resumable."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, task: str, frame: int) -> Path:
        """File of one task's statistics at ``frame``."""
        return self.root / task / f"t{frame:05d}.npz"

    def has(self, task: str, frame: int) -> bool:
        """Whether statistics are saved for ``task`` at ``frame``."""
        return self.path(task, frame).is_file()

    def save(self, task: str, frame: int, arrays: Mapping[str, Any]) -> Path:
        """Save the arrays of one task and frame atomically."""
        path = self.path(task, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(handle, **{k: np.asarray(v) for k, v in arrays.items()})
        os.replace(partial, path)
        return path

    def load(self, task: str, frame: int) -> dict[str, np.ndarray]:
        """Every array saved for one task and frame."""
        with np.load(self.path(task, frame), allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}

    def frames(self, task: str) -> list[int]:
        """Frames with saved statistics for ``task``."""
        return sorted(int(p.stem[1:]) for p in (self.root / task).glob("t*.npz"))

    def tasks(self) -> list[str]:
        """Tasks with saved statistics."""
        return sorted(p.name for p in self.root.iterdir() if p.is_dir()) if self.root.is_dir() else []


def eligible(success: Sequence[bool], minimum: int) -> bool:
    """Whether there are at least ``minimum`` successes and ``minimum`` failures."""
    n_s = int(np.sum(success))
    return min(n_s, len(success) - n_s) >= minimum
