"""RoboCasa (PandaOmron) action layout, action windows and their pairwise distances.

The 12-D ``action`` follows the source dataset's ``modality.json``: ``base_motion`` 0:4 (forward,
lateral, yaw velocity commands in the robot frame and a torso command that is always zero),
``control_mode`` 4 (-1 arm, +1 mobile base), ``end_effector_position`` 5:8 and
``end_effector_rotation`` 8:11 (delta commands in the robot base frame; the rotation is an
axis-angle delta, not an absolute orientation, so there is nothing periodic to wrap) and
``gripper_close`` 11 (-1 open, +1 close). Distances are mean absolute differences (Manhattan) of the
stored values; groups use the Euclidean norm over their axes. Nothing is clipped. Raw channels keep
the unit-free command scale; aggregate channels divide each component by its label-free mean
pairwise distance over the task's training episodes.

Windows are anchored at an observation frame ``t``. ``inst`` is ``a[t]``, ``hist`` the ``H`` actions
ending at ``t`` (inclusive), ``prev`` the ``H`` actions ending at ``t - 1`` (everything decided
before the observation at ``t``) and ``fwd`` the ``H`` actions starting at ``t``. A window that
would leave the labeled episode is undefined; it is never padded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ACTION_DIM = 12
DIM_NAMES = (
    "base_forward", "base_lateral", "base_yaw", "torso", "control_mode",
    "eef_dx", "eef_dy", "eef_dz", "eef_drx", "eef_dry", "eef_drz", "gripper_close",
)
CONSTANT_DIMS = (3,)
ACTIVE_DIMS = tuple(k for k in range(ACTION_DIM) if k not in CONSTANT_DIMS)
ARM_DIMS = (5, 6, 7, 8, 9, 10, 11)
GROUP_DIMS: dict[str, tuple[int, ...]] = {
    "base_motion": (0, 1, 2), "control_mode": (4,), "eef_position": (5, 6, 7), "eef_rotation": (8, 9, 10), "gripper": (11,),
}
DISPLACEMENT_GROUPS = ("base_motion", "eef_position", "eef_rotation")
WINDOWS = ("inst", "hist", "prev", "fwd")

LAYOUT: tuple[dict[str, Any], ...] = (
    {"index": 0, "name": "base_forward", "group": "base_motion", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "forward velocity command of the mobile base (used only in base mode)"},
    {"index": 1, "name": "base_lateral", "group": "base_motion", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "lateral velocity command of the mobile base (used only in base mode)"},
    {"index": 2, "name": "base_yaw", "group": "base_motion", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "yaw rate command of the mobile base (used only in base mode)"},
    {"index": 3, "name": "torso", "group": "base_motion", "unit": "unit-free", "frame": "-",
     "meaning": "torso command; exactly 0 in every analysed frame, excluded from all distances"},
    {"index": 4, "name": "control_mode", "group": "control_mode", "unit": "-1 / +1", "frame": "-",
     "meaning": "-1: arm controlled (base command ignored), +1: mobile base controlled"},
    {"index": 5, "name": "eef_dx", "group": "eef_position", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector position command, x"},
    {"index": 6, "name": "eef_dy", "group": "eef_position", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector position command, y"},
    {"index": 7, "name": "eef_dz", "group": "eef_position", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector position command, z"},
    {"index": 8, "name": "eef_drx", "group": "eef_rotation", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector rotation command (axis-angle), x"},
    {"index": 9, "name": "eef_dry", "group": "eef_rotation", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector rotation command (axis-angle), y"},
    {"index": 10, "name": "eef_drz", "group": "eef_rotation", "unit": "unit-free command in [-1, 1]", "frame": "robot base",
     "meaning": "delta end-effector rotation command (axis-angle), z"},
    {"index": 11, "name": "gripper_close", "group": "gripper", "unit": "-1 / +1", "frame": "-",
     "meaning": "-1: open, +1: close"},
)

# ---- channel names ----------------------------------------------------------------------------


def summary_names(steps: int = 0) -> list[str]:
    names = [f"dim/{DIM_NAMES[k]}" for k in ACTIVE_DIMS] + [f"group/{g}" for g in GROUP_DIMS] + ["vector", "vector_arm"]
    return names + [f"step/{h:02d}" for h in range(steps)]


def cell_names(horizon: int) -> list[str]:
    return [f"cell/{h:02d}/{DIM_NAMES[k]}" for h in range(horizon) for k in ACTIVE_DIMS]


def dynamic_names(deltas: Sequence[int]) -> list[str]:
    names: list[str] = []
    for d in deltas:
        names += [f"da{d}/{g}" for g in GROUP_DIMS] + [f"da{d}/vector"]
        names += [f"cum{d}/{g}" for g in DISPLACEMENT_GROUPS] + [f"cum{d}/vector"]
    return names


def cumulative_forward_names() -> list[str]:
    return [f"cumfwd/{g}" for g in DISPLACEMENT_GROUPS] + ["cumfwd/vector"]


def family_names(deltas: Sequence[int], horizon: int) -> dict[str, list[str]]:
    return {
        "inst": summary_names(),
        "hist": summary_names(horizon),
        "prev": summary_names(horizon),
        "prev_cells": cell_names(horizon),
        "dyn": dynamic_names(deltas),
        "fwd": summary_names(horizon),
        "fwd_cells": cell_names(horizon),
        "cumfwd": cumulative_forward_names(),
    }


# ---- data -------------------------------------------------------------------------------------


def load_episode_actions(root: str | Path, episodes: Sequence[int]) -> dict[int, np.ndarray]:
    """Full-precision ``[length, 12]`` stored actions of the given episodes, in frame order."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    table = ds.dataset(Path(root) / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "action"],
        filter=pc.field("episode_index").isin([int(e) for e in episodes]),
    )
    episode = table.column("episode_index").to_numpy()
    frame = table.column("frame_index").to_numpy()
    column = table.column("action").combine_chunks()
    values = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), -1).astype(np.float64)
    if values.shape[1] != ACTION_DIM:
        raise ValueError(f"action has {values.shape[1]} components, expected {ACTION_DIM}.")
    order = np.lexsort((frame, episode))
    episode, frame, values = episode[order], frame[order], values[order]
    out: dict[int, np.ndarray] = {}
    for e in np.unique(episode):
        rows = episode == e
        if not np.array_equal(frame[rows], np.arange(rows.sum())):
            raise ValueError(f"Episode {e} has non-contiguous frame indices.")
        out[int(e)] = values[rows]
    missing = sorted({int(e) for e in episodes} - set(out))
    if missing:
        raise ValueError(f"No action rows for episodes {missing[:10]}.")
    for e, a in out.items():
        if np.any(a[:, list(CONSTANT_DIMS)] != 0):
            raise ValueError(f"Episode {e} has a nonzero torso command; the constant-dimension assumption fails.")
    return out


# ---- windows ----------------------------------------------------------------------------------


def window_bounds(kind: str, frame: int, horizon: int) -> tuple[int, int]:
    """First and last frame (inclusive) of a window anchored at ``frame``."""
    if kind == "inst":
        return frame, frame
    if kind == "hist":
        return frame - horizon + 1, frame
    if kind == "prev":
        return frame - horizon, frame - 1
    if kind == "fwd":
        return frame, frame + horizon - 1
    raise ValueError(f"Unknown window {kind!r}.")


def window_valid(kind: str, frame: int, length: int, horizon: int) -> bool:
    first, last = window_bounds(kind, frame, horizon)
    return first >= 0 and last <= length - 1


def window_array(actions: Mapping[int, np.ndarray], episodes: Sequence[int], lengths: Sequence[int], positions: Sequence[int],
                 frame: int, kind: str, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """``([M, H, 12], valid [len(positions)])`` windows of the episodes at ``positions``; invalid rows are NaN."""
    first, last = window_bounds(kind, frame, horizon)
    out = np.full((len(positions), last - first + 1, ACTION_DIM), np.nan)
    valid = np.zeros(len(positions), dtype=bool)
    for row, position in enumerate(positions):
        if window_valid(kind, frame, lengths[position], horizon):
            out[row] = actions[episodes[position]][first : last + 1]
            valid[row] = True
    return out, valid


# ---- distances --------------------------------------------------------------------------------


def _group_distance(diff: torch.Tensor, dims: Sequence[int]) -> torch.Tensor:
    """Euclidean norm over the group's axes (absolute difference for one axis) of ``[..., 12]`` absolute differences."""
    if len(dims) == 1:
        return diff[..., dims[0]]
    return diff[..., list(dims)].pow(2).sum(-1).sqrt()


def window_components(w: torch.Tensor, scales: Mapping[str, float], *, steps: bool, cells: bool) -> dict[str, torch.Tensor]:
    """Pairwise ``[N, N]`` distances of ``[N, H, 12]`` action windows, all float64.

    Raw channels (per dimension, per group) are means over the window of the absolute differences
    (Euclidean norm inside a group); ``vector`` is the mean over the active dimensions of
    ``per-dimension distance / scale`` and ``vector_arm`` the same over the seven arm dimensions.
    ``steps`` adds the per-position vectors, ``cells`` the raw position x dimension distances.
    """
    diff = (w[:, None] - w[None, :]).abs()
    per_dim = diff.mean(2)
    out = {f"dim/{DIM_NAMES[k]}": per_dim[..., k] for k in ACTIVE_DIMS}
    for group, dims in GROUP_DIMS.items():
        out[f"group/{group}"] = _group_distance(diff, dims).mean(2)
    inverse = torch.as_tensor([1.0 / scales[f"dim/{DIM_NAMES[k]}"] for k in ACTIVE_DIMS], dtype=w.dtype, device=w.device)
    active = torch.as_tensor(ACTIVE_DIMS, device=w.device)
    out["vector"] = (per_dim[..., active] * inverse).mean(-1)
    arm = [ACTIVE_DIMS.index(k) for k in ARM_DIMS]
    out["vector_arm"] = (per_dim[..., torch.as_tensor(ARM_DIMS, device=w.device)] * inverse[arm]).mean(-1)
    if steps:
        for h in range(w.shape[1]):
            out[f"step/{h:02d}"] = (diff[:, :, h][..., active] * inverse).mean(-1)
    if cells:
        for h in range(w.shape[1]):
            for k in ACTIVE_DIMS:
                out[f"cell/{h:02d}/{DIM_NAMES[k]}"] = diff[:, :, h, k]
    return out


def vector_distances(x: torch.Tensor, groups: Sequence[str]) -> dict[str, torch.Tensor]:
    """Pairwise group distances of ``[N, 12]`` vectors."""
    diff = (x[:, None] - x[None, :]).abs()
    return {g: _group_distance(diff, GROUP_DIMS[g]) for g in groups}


def dynamic_inputs(actions: Mapping[int, np.ndarray], episodes: Sequence[int], lengths: Sequence[int], positions: Sequence[int],
                   frame: int, deltas: Sequence[int], horizon: int, *, forward: bool = False) -> dict[str, np.ndarray]:
    """``[M, 12]`` commanded-motion inputs: command changes, cumulative past displacement, cumulative forward displacement.

    ``da{d}`` is ``a[t] - a[t - d]`` and ``cum{d}`` the sum of ``a[t - d .. t - 1]``; both are undefined
    (omitted) when ``d > t`` as for the state motion channels. ``cumfwd`` is the sum of the next
    ``horizon`` actions, defined for episodes whose forward window is complete.
    """
    out: dict[str, np.ndarray] = {}
    if forward:
        w, valid = window_array(actions, episodes, lengths, positions, frame, "fwd", horizon)
        out["cumfwd"] = np.where(valid[:, None], np.nansum(w, axis=1), np.nan)
        return out
    now = np.stack([actions[episodes[p]][frame] for p in positions])
    for d in deltas:
        if d > frame:
            continue
        out[f"da{d}"] = now - np.stack([actions[episodes[p]][frame - d] for p in positions])
        out[f"cum{d}"] = np.stack([actions[episodes[p]][frame - d : frame].sum(0) for p in positions])
    return out


def dynamic_components(inputs: Mapping[str, torch.Tensor], scales: Mapping[str, float] | None) -> dict[str, torch.Tensor]:
    """Pairwise distances of the dynamic inputs by group and (when ``scales`` is given) their normalised ``vector``."""
    out: dict[str, torch.Tensor] = {}
    for key, x in inputs.items():
        groups = tuple(GROUP_DIMS) if key.startswith("da") else DISPLACEMENT_GROUPS
        parts = vector_distances(x, groups)
        for g, value in parts.items():
            out[f"{key}/{g}"] = value
        if scales is not None:
            out[f"{key}/vector"] = torch.stack([value / scales[f"{key}/{g}"] for g, value in parts.items()]).mean(0)
    return out


# ---- scales -----------------------------------------------------------------------------------


@dataclass
class ScaleAccumulator:
    sums: dict[str, float]
    counts: dict[str, float]

    @classmethod
    def new(cls) -> ScaleAccumulator:
        return cls({}, {})

    def add(self, name: str, matrix: torch.Tensor) -> None:
        n = matrix.shape[0]
        valid = torch.isfinite(matrix)
        valid.fill_diagonal_(False)
        self.sums[name] = self.sums.get(name, 0.0) + float(matrix.double()[valid].sum().item()) / 2.0
        self.counts[name] = self.counts.get(name, 0.0) + float(valid.sum().item()) / 2.0

    def result(self) -> dict[str, float]:
        return {name: self.sums[name] / self.counts[name] for name in self.sums if self.counts[name] > 0}


def pooled_scales(parts: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, float]:
    accumulator = ScaleAccumulator.new()
    for part in parts:
        for name, matrix in part.items():
            accumulator.add(name, matrix)
    return accumulator.result()
