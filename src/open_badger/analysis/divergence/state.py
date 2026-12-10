"""Robot proprioceptive state: layout, physical meaning, distances and motion channels.

``observation.state`` of the RoboCasa (PandaOmron) LeRobot datasets has 16 components, laid out as
in the source dataset's ``modality.json`` (``base_position`` 0:3, ``base_rotation`` 3:7,
``end_effector_position_relative`` 7:10, ``end_effector_rotation_relative`` 10:14,
``gripper_qpos`` 14:16). Quaternions are ``(x, y, z, w)``; the value ranges in the dataset
statistics confirm it (base rotation has x = y = 0, only z and w vary). The dataset carries no
arm joint positions or velocities, so no joint-space analysis is possible.

Distances respect the geometry: positions use Euclidean distance in metres, rotations the geodesic
angle ``2 * atan2(|r_xyz|, |r_w|)`` of the relative quaternion ``q_i * conj(q_j)`` (sign-invariant,
so ``q`` and ``-q`` are identical, and periodic for yaw), and the gripper its opening width
(``finger_0 - finger_1``). Raw per-component distances are kept in physical units; a channel's
``scale`` (its mean pairwise distance over the training episodes) turns them into unit-free values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATE_DIM = 16

#: (name, slice, unit, meaning)
STATE_GROUPS: tuple[tuple[str, slice, str, str], ...] = (
    ("base_position", slice(0, 3), "m", "mobile base position (x, y, z) in the world frame"),
    ("base_rotation", slice(3, 7), "unit quaternion (x, y, z, w)", "mobile base orientation in the world frame (yaw only)"),
    ("eef_position", slice(7, 10), "m", "end-effector position (x, y, z) relative to the robot base"),
    ("eef_rotation", slice(10, 14), "unit quaternion (x, y, z, w)", "end-effector orientation relative to the robot base"),
    ("gripper", slice(14, 16), "m", "the two gripper finger joint positions (mirror images of each other)"),
)

DIM_NAMES = (
    "base_position_x", "base_position_y", "base_position_z",
    "base_rotation_qx", "base_rotation_qy", "base_rotation_qz", "base_rotation_qw",
    "eef_position_x", "eef_position_y", "eef_position_z",
    "eef_rotation_qx", "eef_rotation_qy", "eef_rotation_qz", "eef_rotation_qw",
    "gripper_finger_0", "gripper_finger_1",
)
GROUP_NAMES = ("base_position", "base_rotation", "eef_position", "eef_rotation", "gripper_width")
#: Components of the unit-free state vector: coordinates plus one geodesic angle per rotation.
VECTOR_COMPONENTS = (
    "base_position_x", "base_position_y", "base_position_z", "base_rotation",
    "eef_position_x", "eef_position_y", "eef_position_z", "eef_rotation",
    "gripper_finger_0", "gripper_finger_1",
)


def state_layout() -> list[dict[str, Any]]:
    """One record per state component: index, name, group, unit and physical meaning."""
    rows = []
    for name, span, unit, meaning in STATE_GROUPS:
        for index in range(span.start, span.stop):
            rows.append(
                {"index": index, "name": DIM_NAMES[index], "group": name, "unit": unit, "meaning": meaning,
                 "note": "quaternion component: sign-ambiguous, analysed through the geodesic angle channel"
                 if "quaternion" in unit else ""}
            )
    return rows


# ---- quaternions ------------------------------------------------------------------------------


def normalize_quaternions(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (x, y, z, w)."""
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions in (x, y, z, w) order."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def quaternion_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Conjugate (inverse rotation) of unit quaternions."""
    return q * torch.tensor([-1.0, -1.0, -1.0, 1.0], dtype=q.dtype, device=q.device)


def geodesic_angles(q: torch.Tensor) -> torch.Tensor:
    """``[N, N]`` rotation angle (radians, in ``[0, pi]``) between every pair of unit quaternions."""
    q = normalize_quaternions(q)
    relative = quaternion_multiply(q[:, None, :], quaternion_conjugate(q)[None, :, :])
    return 2.0 * torch.atan2(relative[..., :3].norm(dim=-1), relative[..., 3].abs())


def rotation_vectors(q: torch.Tensor) -> torch.Tensor:
    """Axis-angle vectors (radians) of unit quaternions, using the shorter rotation (``w >= 0``)."""
    q = normalize_quaternions(q)
    q = torch.where(q[..., 3:4] < 0, -q, q)
    sine = q[..., :3].norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sine, q[..., 3:4])
    safe = sine.clamp_min(1e-12)
    return torch.where(sine > 1e-9, q[..., :3] / safe * angle, 2.0 * q[..., :3])


def relative_rotation_vectors(now: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """Rotation (axis-angle) that takes the orientation ``before`` to the orientation ``now``."""
    return rotation_vectors(quaternion_multiply(normalize_quaternions(now), quaternion_conjugate(normalize_quaternions(before))))


# ---- distances --------------------------------------------------------------------------------


def _abs_diff(values: torch.Tensor) -> torch.Tensor:
    return (values[:, None] - values[None, :]).abs()


def _euclid(values: torch.Tensor) -> torch.Tensor:
    return (values[:, None, :] - values[None, :, :]).norm(dim=-1)


def static_components(state: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pairwise ``[N, N]`` distances of every state component and physical group (float64)."""
    state = state.double()
    out = {DIM_NAMES[i]: _abs_diff(state[:, i]) for i in range(STATE_DIM)}
    out["base_position"] = _euclid(state[:, 0:3])
    out["base_rotation"] = geodesic_angles(state[:, 3:7])
    out["eef_position"] = _euclid(state[:, 7:10])
    out["eef_rotation"] = geodesic_angles(state[:, 10:14])
    out["gripper_width"] = _abs_diff(state[:, 14] - state[:, 15])
    return out


def motion_components(now: torch.Tensor, before: torch.Tensor) -> dict[str, torch.Tensor]:
    """Distances between the *changes* of the state over an interval (differences of displacements)."""
    now, before = now.double(), before.double()
    return {
        "base_position": _euclid(now[:, 0:3] - before[:, 0:3]),
        "base_rotation": _euclid(relative_rotation_vectors(now[:, 3:7], before[:, 3:7])),
        "eef_position": _euclid(now[:, 7:10] - before[:, 7:10]),
        "eef_rotation": _euclid(relative_rotation_vectors(now[:, 10:14], before[:, 10:14])),
        "gripper_width": _abs_diff((now[:, 14] - now[:, 15]) - (before[:, 14] - before[:, 15])),
    }


class StateChannels:
    """The named distance channels of the state at one timestep, for static and motion views."""

    def __init__(self, deltas: Sequence[int]) -> None:
        self.deltas = tuple(int(d) for d in deltas)
        self.static_names = (*DIM_NAMES, *GROUP_NAMES, "vector_naive", "vector_proper")
        self.motion_names = tuple(
            f"d{delta}/{name}" for delta in self.deltas for name in (*GROUP_NAMES, "vector")
        )
        self.names = (*self.static_names, *self.motion_names)

    def components(self, now: torch.Tensor, before: Mapping[int, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Every state channel at one frame: dimensions, groups and motion over each interval."""
        parts = dict(static_components(now))
        for delta in self.deltas:
            for name, value in motion_components(now, before[delta]).items():
                parts[f"d{delta}/{name}"] = value
        return parts

    def channels(self, parts: Mapping[str, torch.Tensor], scales: Mapping[str, float]) -> torch.Tensor:
        """``[K, N, N]`` channels in ``names`` order (per-dimension and group channels in physical units)."""

        def normalized(key: str) -> torch.Tensor:
            return parts[key] / max(float(scales[key]), 1e-300)

        stack = [parts[name] for name in (*DIM_NAMES, *GROUP_NAMES)]
        stack.append(torch.stack([normalized(name) for name in DIM_NAMES]).mean(0))
        stack.append(torch.stack([normalized(name) for name in VECTOR_COMPONENTS]).mean(0))
        for delta in self.deltas:
            stack.extend(parts[f"d{delta}/{name}"] for name in GROUP_NAMES)
            stack.append(torch.stack([normalized(f"d{delta}/{name}") for name in GROUP_NAMES]).mean(0))
        return torch.stack(stack)

    def component_names(self) -> list[str]:
        """Names of the components, in order."""
        keys = [*DIM_NAMES, *GROUP_NAMES]
        keys += [f"d{delta}/{name}" for delta in self.deltas for name in GROUP_NAMES]
        return keys

    def units(self) -> dict[str, str]:
        """Unit of each component."""
        unit: dict[str, str] = {}
        for _, span, group_unit, _ in STATE_GROUPS:
            for index in range(span.start, span.stop):
                unit[DIM_NAMES[index]] = "unit-quaternion component" if "quaternion" in group_unit else group_unit
        unit.update(base_position="m", base_rotation="rad", eef_position="m", eef_rotation="rad",
                    gripper_width="m", vector_naive="unit-free", vector_proper="unit-free")
        for delta in self.deltas:
            for name, value in (("base_position", "m"), ("base_rotation", "rad"), ("eef_position", "m"),
                                ("eef_rotation", "rad"), ("gripper_width", "m"), ("vector", "unit-free")):
                unit[f"d{delta}/{name}"] = value
        return {name: unit[name] for name in self.names}


# ---- data -------------------------------------------------------------------------------------


def load_episode_states(root: str | Path, episodes: Sequence[int]) -> dict[int, np.ndarray]:
    """Full-precision ``[length, 16]`` states of the given episodes, in frame order."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    table = ds.dataset(Path(root) / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "observation.state"],
        filter=pc.field("episode_index").isin([int(e) for e in episodes]),
    )
    episode = table.column("episode_index").to_numpy()
    frame = table.column("frame_index").to_numpy()
    column = table.column("observation.state").combine_chunks()
    values = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), -1).astype(np.float64)
    if values.shape[1] != STATE_DIM:
        raise ValueError(f"observation.state has {values.shape[1]} components, expected {STATE_DIM}.")
    out: dict[int, np.ndarray] = {}
    order = np.lexsort((frame, episode))
    episode, frame, values = episode[order], frame[order], values[order]
    for e in np.unique(episode):
        rows = episode == e
        if not np.array_equal(frame[rows], np.arange(rows.sum())):
            raise ValueError(f"Episode {e} has non-contiguous frame indices.")
        out[int(e)] = values[rows]
    missing = sorted({int(e) for e in episodes} - set(out))
    if missing:
        raise ValueError(f"No state rows for episodes {missing[:10]}.")
    return out


def state_statistics(states: Mapping[int, np.ndarray], lengths: Mapping[int, int]) -> dict[str, Any]:
    """Per-component statistics over the analysed frames of the training episodes (raw units)."""
    stacked = np.concatenate([states[e][: lengths[e]] for e in sorted(states)])
    q = np.quantile(stacked, [0.01, 0.99], axis=0)
    layout = state_layout()
    return {
        "frames": len(stacked),
        "components": [
            {**row, "mean": float(stacked[:, row["index"]].mean()), "std": float(stacked[:, row["index"]].std()),
             "q01": float(q[0, row["index"]]), "q99": float(q[1, row["index"]]),
             "min": float(stacked[:, row["index"]].min()), "max": float(stacked[:, row["index"]].max())}
            for row in layout
        ],
    }


def frame_before(states: np.ndarray, frame: int, delta: int) -> np.ndarray:
    """State ``delta`` frames before ``frame`` (the episode's first frame before it starts, as for the latents)."""
    return states[max(frame - delta, 0)]
