"""Open native LeRobot datasets with temporal windows resolved from the data config."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DEFAULT_TOLERANCE_S = 1.0e-4


def build_delta_timestamps(
    sampling_config: Mapping[str, Any],
    *,
    fps: float,
    observation_keys: Iterable[str],
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> dict[str, list[float]] | None:
    """Translate horizon/history settings into LeRobot ``delta_timestamps``.

    ``action`` receives ``action_horizon`` future offsets starting at the current
    frame (none when the horizon is zero). When ``observation_history_steps > 1``, every observation key receives
    that many offsets ending at the current frame (oldest first). LeRobot clamps
    out-of-episode offsets to the episode boundary and reports them in
    ``<key>_is_pad``.
    """
    if fps <= 0:
        raise ValueError("fps must be greater than zero.")
    action_horizon = int(sampling_config.get("action_horizon", 1))
    if action_horizon < 0:
        raise ValueError("data.sampling.action_horizon must be non-negative.")
    history_steps = int(sampling_config.get("observation_history_steps", 1))
    if history_steps < 1:
        raise ValueError("data.sampling.observation_history_steps must be at least one.")

    action_stride = _frame_stride(
        sampling_config.get("action_spacing_seconds"),
        fps=fps,
        tolerance_s=tolerance_s,
        name="data.sampling.action_spacing_seconds",
    )
    # Always request a window, even for horizon one, so batches have a consistent
    # [horizon, action_dim] chunk and an ``action_is_pad`` mask. Horizon zero
    # (e.g. value critics) loads no action chunk at all.
    delta_timestamps: dict[str, list[float]] = {}
    if action_horizon > 0:
        delta_timestamps["action"] = [
            step * action_stride / fps for step in range(action_horizon)
        ]

    if history_steps > 1:
        history_stride = _frame_stride(
            sampling_config.get("observation_history_spacing_seconds"),
            fps=fps,
            tolerance_s=tolerance_s,
            name="data.sampling.observation_history_spacing_seconds",
        )
        offsets = [
            -(history_steps - 1 - step) * history_stride / fps for step in range(history_steps)
        ]
        for key in observation_keys:
            delta_timestamps[key] = list(offsets)
    return delta_timestamps or None


def observation_history_stride(sampling_config: Mapping[str, Any], *, fps: float) -> int:
    """Frames between consecutive history observations."""
    return _frame_stride(
        sampling_config.get("observation_history_spacing_seconds"),
        fps=fps,
        tolerance_s=float(sampling_config.get("tolerance_s", DEFAULT_TOLERANCE_S)),
        name="data.sampling.observation_history_spacing_seconds",
    )


def open_lerobot_dataset(
    data_config: Mapping[str, Any],
    *,
    episodes: Iterable[int] | None = None,
) -> LeRobotDataset:
    """Open the configured source as a map-style ``LeRobotDataset``.

    ``episodes`` overrides ``data.source.episodes`` (used for train/validation splits).
    """
    source = data_config.get("source", {}) or {}
    sampling = data_config.get("sampling", {}) or {}
    dataset_id = source.get("dataset_id")
    if not dataset_id:
        raise ValueError("Set data.source.dataset_id in the data config or pass --dataset-id.")
    backend = str(source.get("backend", "huggingface")).lower()
    if backend not in {"huggingface", "local"}:
        raise ValueError(f"Data source backend {backend!r} is not implemented.")
    root = source.get("root")
    if backend == "local":
        if not root:
            raise ValueError("data.source.root is required with the local backend.")
        if not (Path(root) / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"LeRobot metadata not found under local data root: {root}")
    revision = source.get("revision")
    tolerance_s = float(sampling.get("tolerance_s", DEFAULT_TOLERANCE_S))

    metadata = LeRobotDatasetMetadata(str(dataset_id), root=root, revision=revision)
    episodes = source.get("episodes") if episodes is None else list(episodes)
    if episodes is not None:
        episodes = [int(episode) for episode in episodes]
        invalid = sorted(
            {episode for episode in episodes if not 0 <= episode < metadata.total_episodes}
        )
        if not episodes or invalid:
            raise ValueError(
                f"data.source.episodes must select existing episodes in "
                f"[0, {metadata.total_episodes}); invalid: {invalid or 'empty selection'}."
            )
        episodes = sorted(set(episodes))

    delta_timestamps = build_delta_timestamps(
        sampling,
        fps=float(metadata.fps),
        observation_keys=[key for key in metadata.features if key.startswith("observation.")],
        tolerance_s=tolerance_s,
    )
    return LeRobotDataset(
        str(dataset_id),
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        tolerance_s=tolerance_s,
        revision=revision,
        video_backend=source.get("video_backend"),
        download_videos=bool(source.get("download_videos", True)),
    )


def _frame_stride(
    spacing_seconds: Any,
    *,
    fps: float,
    tolerance_s: float,
    name: str,
) -> int:
    if spacing_seconds is None:
        return 1
    spacing = float(spacing_seconds)
    stride = round(spacing * fps)
    if spacing <= 0 or stride < 1 or abs(spacing - stride / fps) > tolerance_s:
        raise ValueError(
            f"{name}={spacing} must be a positive multiple of the dataset frame period "
            f"(1/{fps:g} s)."
        )
    return stride
