"""Facts about the stored action representation, measured on the analysed episodes."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from open_badger.analysis.actions import ACTION_DIM, ACTIVE_DIMS, DIM_NAMES, LAYOUT

CHUNK = 16


def source_modalities(dataset_root: Path) -> dict[str, Any]:
    """The action layout of every source RoboCasa task directory next to the merged dataset (must all agree)."""
    found: dict[str, dict[str, list[int]]] = {}
    for path in sorted((dataset_root.parent / "robocasa" / "pretrain_atomic").glob("*/lerobot/meta/modality.json")):
        action = json.loads(path.read_text(encoding="utf-8"))["action"]
        found[path.parents[2].name] = {name: [int(v["start"]), int(v["end"])] for name, v in action.items()}
    layouts = {json.dumps(v, sort_keys=True) for v in found.values()}
    return {"tasks": len(found), "identical": len(layouts) == 1, "layout": next(iter(found.values())) if found else None}


def dimension_statistics(frames: np.ndarray, critic_stats: Mapping[str, Sequence[float]] | None) -> list[dict[str, Any]]:
    q = np.quantile(frames, [0.01, 0.99], axis=0)
    rows = []
    for k in range(ACTION_DIM):
        x = frames[:, k]
        row = {
            "index": k, "name": DIM_NAMES[k], "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
            "std": float(x.std()), "q01": float(q[0, k]), "q99": float(q[1, k]),
            "fraction_abs_above_1": float(np.mean(np.abs(x) > 1)), "fraction_exactly_zero": float(np.mean(x == 0)),
            "distinct_values": int(len(np.unique(x))),
        }
        if critic_stats is not None:
            low, high = float(critic_stats["q01"][k]), float(critic_stats["q99"][k])
            span = high - low
            row.update(critic_q01=low, critic_q99=high, critic_span=span,
                       std_in_critic_units=float(x.std() / (span / 2.0)) if span > 0 else None,
                       critic_normalised_extreme=float(np.abs(2.0 * (x - low) / span - 1.0).max()) if span > 0 else None)
        rows.append(row)
    return rows


def chunk_structure(actions: Mapping[int, np.ndarray], horizon: int = CHUNK) -> dict[str, Any]:
    """Mean step-to-step change of the arm commands by position inside a ``horizon``-frame block."""
    by_position = np.zeros(horizon)
    counts = np.zeros(horizon)
    argmax = []
    for a in actions.values():
        change = np.abs(np.diff(a[:, 5:11], axis=0)).sum(1)  # change[t] = |a[t + 1] - a[t]|
        position = np.arange(len(change)) % horizon
        by_position += np.bincount(position, weights=change, minlength=horizon)
        counts += np.bincount(position, minlength=horizon)
        mean = np.bincount(position, weights=change, minlength=horizon) / np.maximum(np.bincount(position, minlength=horizon), 1)
        argmax.append(int(np.argmax(mean)))
    mean = by_position / counts
    boundary = int(horizon - 1)
    return {
        "block_frames": horizon,
        "mean_abs_change_by_position": mean.tolist(),
        "note": f"entry p is the mean |a[t+1] - a[t]| (arm dims) over t with t mod {horizon} = p; p = {boundary} is the step into a new block",
        "boundary_over_median_inside": float(mean[boundary] / np.median(np.delete(mean, boundary))),
        "episodes": len(argmax),
        "episodes_with_largest_change_at_block_boundary": int(sum(a == boundary for a in argmax)),
    }


def _rotation_vectors(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(q[:, 3:4] < 0, -q, q)
    sine = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
    angle = 2.0 * np.arctan2(sine, q[:, 3:4])
    return np.where(sine > 1e-9, q[:, :3] / np.maximum(sine, 1e-12) * angle, 2.0 * q[:, :3])


def _quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)


def realized_motion(actions: Mapping[int, np.ndarray], states: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """How the stored commands relate to the next-frame change of the recorded state (regression through the origin)."""
    rows = defaultdict(list)
    for e, a in actions.items():
        s = states[e]
        n = len(a) - 1
        q = s[:, 10:14]
        conj = q[:-1] * np.array([-1.0, -1.0, -1.0, 1.0])
        rows["act"].append(a[:n])
        rows["dpos"].append(s[1:, 7:10] - s[:-1, 7:10])
        rows["rot_base"].append(_rotation_vectors(_quaternion_multiply(q[1:], conj)))
        rows["rot_local"].append(_rotation_vectors(_quaternion_multiply(conj, q[1:])))
        yaw = 2.0 * np.arctan2(s[:, 5], s[:, 6])
        dp = s[1:, 0:2] - s[:-1, 0:2]
        c, sn = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        rows["base"].append(np.stack([c * dp[:, 0] + sn * dp[:, 1], -sn * dp[:, 0] + c * dp[:, 1],
                                      np.angle(np.exp(1j * (yaw[1:] - yaw[:-1])))], 1))
        rows["width"].append(s[:n, 14] - s[:n, 15])
        rows["width_next"].append(s[1:, 14] - s[1:, 15])
    v = {k: np.concatenate(x) for k, x in rows.items()}
    arm, base_mode = v["act"][:, 4] < 0, v["act"][:, 4] > 0

    def fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        return {"slope_per_unit": float((x * y).sum() / (x * x).sum()), "correlation": float(np.corrcoef(x, y)[0, 1])}

    def matrix(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
        return [[float(np.corrcoef(x[:, i], y[:, j])[0, 1]) for j in range(3)] for i in range(3)]

    return {
        "arm_mode_frames": int(arm.sum()), "base_mode_frames": int(base_mode.sum()),
        "eef_position_vs_state_delta": {c: fit(v["act"][arm, 5 + i], v["dpos"][arm, i]) for i, c in enumerate("xyz")},
        "eef_rotation_vs_state_delta": {
            "slope_per_unit": [float((v["act"][arm, 8 + i] * v["rot_base"][arm, i]).sum() / (v["act"][arm, 8 + i] ** 2).sum()) for i in range(3)],
            "correlation_with_base_frame_rotation": matrix(v["act"][arm, 8:11], v["rot_base"][arm]),
            "correlation_with_local_frame_rotation": matrix(v["act"][arm, 8:11], v["rot_local"][arm])},
        "base_vs_state_delta": {name: fit(v["act"][base_mode, i], v["base"][base_mode, i])
                                for i, name in enumerate(("forward", "lateral", "yaw"))},
        "gripper_width_when_command": {"close": float(v["width"][v["act"][:, 11] > 0].mean()), "open": float(v["width"][v["act"][:, 11] < 0].mean())},
        "note": "slopes are realised state change per frame per unit of command; the state is recorded before the command of the same frame",
    }


def episode_summary(actions: Mapping[int, np.ndarray], records: Mapping[int, Mapping[str, Any]], labeled: Mapping[int, int]) -> dict[str, Any]:
    stored = np.array([len(actions[e]) for e in actions])
    lab = np.array([labeled[e] for e in actions])
    mode = defaultdict(lambda: [0, 0, 0.0])
    for e, a in actions.items():
        cell = mode[(records[e]["task"], bool(records[e]["success"]))]
        cell[0] += 1
        cell[1] += int((a[: labeled[e], 4] > 0).any())
        cell[2] += float((a[: labeled[e], 4] > 0).mean())
    return {
        "episodes": len(actions), "stored_frames": int(stored.sum()), "labeled_frames": int(lab.sum()),
        "frames_after_first_success_excluded": int((stored - lab).sum()),
        "labeled_length_mod_16": {str(k): int(v) for k, v in zip(*np.unique(lab % CHUNK, return_counts=True), strict=True)},
        "base_mode_by_task_outcome": {f"{t}/{'success' if s else 'failure'}": {"episodes": c[0], "with_base_mode": c[1], "mean_share": c[2] / c[0]}
                                      for (t, s), c in sorted(mode.items())},
    }


def active_dimension_names() -> list[str]:
    return [DIM_NAMES[k] for k in ACTIVE_DIMS]


def layout_rows() -> list[dict[str, Any]]:
    return [dict(row) for row in LAYOUT]
