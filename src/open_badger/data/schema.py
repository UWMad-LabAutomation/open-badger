"""Model-independent dataset metadata used to configure models and runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FeatureMetadata:
    """Schema information for one dataset feature."""

    # `name` is the canonical dataset key; `kind` identifies how the feature
    # is used, while `shape` and `dtype` describe the stored tensor values.
    name: str
    kind: str
    shape: tuple[int, ...]
    dtype: str
    # Optional per-dimension labels and physical units preserve robot-specific
    # meaning such as joint order, gripper position, or radians versus meters.
    names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {"image", "state", "action", "other"}:
            raise ValueError(f"Unsupported feature kind: {self.kind!r}")
        if any(dimension < 0 for dimension in self.shape):
            raise ValueError("Feature dimensions must be non-negative.")

    @classmethod
    def from_lerobot(cls, name: str, feature: Mapping[str, Any]) -> FeatureMetadata:
        """Classify one entry of LeRobot's ``meta.features`` mapping."""
        dtype = str(feature.get("dtype", ""))
        if dtype in {"image", "video"}:
            kind = "image"
        elif name == "action" or name.endswith(".action"):
            kind = "action"
        elif name == "state" or name.endswith(".state"):
            kind = "state"
        else:
            kind = "other"
        return cls(
            name=name,
            kind=kind,
            shape=tuple(int(dimension) for dimension in feature.get("shape", ())),
            dtype=dtype,
            names=tuple(str(value) for value in feature.get("names") or ()),
            units=tuple(str(value) for value in feature.get("units") or ()),
        )


@dataclass(frozen=True)
class DatasetMetadata:
    """Dataset-level metadata for the opened (possibly episode-filtered) dataset."""

    dataset_id: str
    revision: str
    fps: float
    total_frames: int
    total_episodes: int
    features: dict[str, FeatureMetadata]
    stats: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.dataset_id:
            raise ValueError("dataset_id must not be empty.")
        if self.fps <= 0:
            raise ValueError("fps must be greater than zero.")
        if self.total_frames < 0 or self.total_episodes < 0:
            raise ValueError("Dataset counts must be non-negative.")

    @classmethod
    def from_lerobot(cls, dataset: Any) -> DatasetMetadata:
        """Describe an opened ``LeRobotDataset``; counts reflect the selected episodes."""
        meta = dataset.meta
        return cls(
            dataset_id=str(dataset.repo_id),
            revision=str(dataset.revision),
            fps=float(meta.fps),
            total_frames=int(dataset.num_frames),
            total_episodes=int(dataset.num_episodes),
            features={
                name: FeatureMetadata.from_lerobot(name, feature)
                for name, feature in meta.features.items()
            },
            stats=meta.stats,
        )

    @property
    def action_feature(self) -> FeatureMetadata | None:
        """The action feature, if any."""
        return next((feature for feature in self.features.values() if feature.kind == "action"), None)

    @property
    def state_feature(self) -> FeatureMetadata | None:
        """The robot-state feature, if any."""
        return next((feature for feature in self.features.values() if feature.kind == "state"), None)

    @property
    def camera_keys(self) -> tuple[str, ...]:
        """Names of the image features."""
        return tuple(feature.name for feature in self.features.values() if feature.kind == "image")
