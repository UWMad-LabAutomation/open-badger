"""Per-sample supervision weights of the value cross-entropy, by task and anchor frame.

A ``supervision_weighting`` block of the model config selects a ``profile``:

* ``uniform``: every sample has weight 1.
* ``onset_ramp``: each task lists a divergence ``onset`` frame (or ``null`` for uniform weight 1). A
  task's weight is ``min_weight`` before the onset window, rises linearly to 1 across the
  ``ramp_frames``-wide window centred on the onset and stays 1 after it. The weight depends only on
  the task and the anchor frame, so human and autonomous episodes of a task share it.

``normalization: global_mean`` divides the loss by the mean weight over the training anchors (a
constant fixed before training), ``none`` leaves the weights as they are. New profiles are added to
``PROFILES``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

NORMALIZATIONS = ("global_mean", "none")
PHASES = ("pre", "transition", "post")
PHASE_METRICS = ("cross_entropy", "expected_return_mae", "expected_abs_bin_error")


def _uniform(weighting: SupervisionWeighting, tasks: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    return torch.ones(tasks.shape, dtype=torch.float64, device=tasks.device)


def _onset_ramp(weighting: SupervisionWeighting, tasks: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    onset = weighting.onset_of(tasks)
    progress = ((frames.to(torch.float64) - (onset - weighting.ramp_frames / 2)) / weighting.ramp_frames).clamp(0.0, 1.0)
    ramp = weighting.min_weight + (1.0 - weighting.min_weight) * progress
    return torch.where(torch.isnan(onset), torch.ones_like(ramp), ramp)


PROFILES: dict[str, Callable[[SupervisionWeighting, torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "uniform": _uniform,
    "onset_ramp": _onset_ramp,
}


@dataclass(frozen=True)
class SupervisionWeighting:
    """Per-sample weights of the value cross-entropy for one profile, plus the divergence phases of each task."""

    profile: str
    task_names: tuple[str, ...]
    normalization: str = "global_mean"
    min_weight: float = 1.0
    ramp_frames: float = 1.0
    onsets: Mapping[str, int | None] | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None, task_names: Sequence[str]) -> SupervisionWeighting | None:
        """``None`` when the model config has no ``supervision_weighting`` block."""
        if not config:
            return None
        profile = str(config.get("profile", ""))
        if profile not in PROFILES:
            raise ValueError(f"supervision_weighting.profile must be one of {sorted(PROFILES)}, got {profile!r}.")
        normalization = str(config.get("normalization", "global_mean"))
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"supervision_weighting.normalization must be one of {NORMALIZATIONS}.")
        names = tuple(str(n) for n in task_names)
        onsets: dict[str, int | None] = {}
        if profile == "onset_ramp" or config.get("onsets"):
            listed = config.get("onsets") or {}
            unknown, missing = sorted(set(listed) - set(names)), [n for n in names if n not in listed]
            if unknown or missing:
                raise ValueError(
                    f"supervision_weighting.onsets must list every task (null for uniform): unknown {unknown}, missing {missing}."
                )
            for name in names:
                value = listed[name]
                if value is not None and (isinstance(value, bool) or int(value) != value or value < 0):
                    raise ValueError(f"The onset of {name} must be a non-negative integer frame or null, got {value!r}.")
                onsets[name] = None if value is None else int(value)
        min_weight, ramp = float(config.get("min_weight", 1.0)), float(config.get("ramp_frames", 1.0))
        if not 0.0 < min_weight <= 1.0:
            raise ValueError("supervision_weighting.min_weight must be in (0, 1].")
        if ramp <= 0:
            raise ValueError("supervision_weighting.ramp_frames must be positive.")
        return cls(profile, names, normalization, min_weight, ramp, onsets)

    @property
    def weighted(self) -> bool:
        """False for ``uniform``: the loss is then the plain value cross-entropy and the onsets only define evaluation phases."""
        return self.profile != "uniform"

    def onset_of(self, task_ids: torch.Tensor) -> torch.Tensor:
        """Float64 onset frame of every task id, NaN for tasks without one."""
        return torch.tensor(
            [float("nan") if (self.onsets or {}).get(name) is None else float(self.onsets[name]) for name in self.task_names],
            dtype=torch.float64, device=task_ids.device,
        )[task_ids.reshape(-1).long()]

    def phases(self, task_ids: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """Divergence phase of anchors: 0 before the ramp window, 1 inside it (closed), 2 after it, -1 for tasks without an onset."""
        onset = self.onset_of(task_ids)
        frames = frames.reshape(-1).to(torch.float64)
        half = self.ramp_frames / 2
        phase = torch.where(frames < onset - half, 0, torch.where(frames > onset + half, 2, 1))
        return torch.where(torch.isnan(onset), -1, phase)

    def weights(self, task_ids: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """Float64 weights of anchors given their task ids and anchor frames."""
        return PROFILES[self.profile](self, task_ids.reshape(-1).long(), frames.reshape(-1))

    def fixed_mean(self, task_ids: torch.Tensor, frames: torch.Tensor) -> float:
        """The normalizer: mean weight over the anchors of the training sampling distribution (1 without normalization)."""
        if self.normalization == "none":
            return 1.0
        mean = float(self.weights(task_ids, frames).mean())
        if not mean > 0:
            raise ValueError("The mean supervision weight must be positive.")
        return mean

    def to_dict(self) -> dict[str, Any]:
        """Settings recorded in the checkpoint identity and the run manifest."""
        return {
            "profile": self.profile, "normalization": self.normalization, "min_weight": self.min_weight,
            "ramp_frames": self.ramp_frames, "onsets": dict(self.onsets or {}),
        }

    def summary(self, task_ids: torch.Tensor, frames: torch.Tensor, normalizer: float) -> list[str]:
        """Printable per-task onset, anchor share, mean weight and effective share of the loss."""
        weights = self.weights(task_ids, frames)
        lines = [f"{'task':<28}{'onset':>6}{'anchors':>9}{'mean w':>8}{'share of loss':>15}"]
        total = float(weights.sum())
        for i, name in enumerate(self.task_names):
            rows = task_ids.reshape(-1).long() == i
            if not rows.any():
                continue
            onset = (self.onsets or {}).get(name)
            lines.append(
                f"{name:<28}{'-' if onset is None else onset:>6}{int(rows.sum()):>9}{float(weights[rows].mean()):>8.3f}"
                f"{float(weights[rows].sum()) / total:>15.3f}"
            )
        lines.append(f"normalizer (mean weight over {len(frames)} training anchors): {normalizer:.6f}")
        return lines


def phase_ratios(metrics: dict[str, float]) -> dict[str, float]:
    """Turn the pooled phase numerators of :func:`evaluate` into per-phase means.

    A model reports ``phase_<p>_frac`` (share of its batch in phase ``p``) and
    ``phase_<p>_<metric>_num`` (batch mean of the metric where in phase ``p``, else 0). Pooled over any
    set of groups their ratio is the metric's mean over that phase's anchors: ``<prefix>/<p>_<metric>``,
    with the share of anchors as ``<prefix>/<p>_fraction``. Prefixes with no anchor in a phase get no entry.
    """
    out = dict(metrics)
    for key in metrics:
        for phase in PHASES:
            suffix = f"/phase_{phase}_frac"
            if not key.endswith(suffix):
                continue
            prefix, fraction = key[: -len(suffix)], metrics[key]
            for name in (f"{prefix}/phase_{phase}_{m}_num" for m in PHASE_METRICS):
                out.pop(name, None)
            del out[key]
            if fraction > 0:
                out[f"{prefix}/{phase}_fraction"] = fraction
                for m in PHASE_METRICS:
                    out[f"{prefix}/{phase}_{m}"] = metrics[f"{prefix}/phase_{phase}_{m}_num"] / fraction
    return out
