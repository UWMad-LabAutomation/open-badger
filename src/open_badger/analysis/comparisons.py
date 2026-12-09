"""Pick and render representative observation comparisons from the saved distances.

Every figure shows camera frames of real episodes: opposite-outcome pairs with nearly identical
latents, a failed episode around a candidate divergence point beside its nearest successful episode,
failed episodes that stay close to successes, and failed episodes that separate strongly. The
selection is deterministic and written next to the images so each panel can be traced.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.distances import DistanceStore
from open_badger.analysis.metrics import MetricConfig
from open_badger.analysis.plots import pyplot

FrameProvider = Callable[[int, int], list[np.ndarray]]


def nearest(store: DistanceStore, task: str, frame: int, episode: int, success: bool) -> tuple[int, float] | None:
    """The episode of outcome ``success`` nearest to ``episode`` at ``frame`` and its distance."""
    saved = store.load(task, frame)
    episodes, outcomes = saved["episodes"], saved["success"].astype(bool)
    rows = np.flatnonzero(episodes == episode)
    if not len(rows):
        return None
    row = saved["distances"][rows[0]].copy()
    row[rows[0]] = np.inf
    row = np.where(np.isnan(row), np.inf, row)
    candidates = np.flatnonzero(outcomes == success)
    candidates = candidates[candidates != rows[0]]
    if not len(candidates):
        return None
    best = candidates[np.argmin(row[candidates])]
    return int(episodes[best]), float(row[best])


def select_nearly_identical(
    store: DistanceStore, task: str, timesteps: pd.DataFrame, *, min_frame: int, count: int
) -> list[dict[str, Any]]:
    """Opposite-outcome pairs closest to each other relative to that timestep's typical pair distance."""
    found = []
    for frame in timesteps[(timesteps["suitable"] == 1.0) & (timesteps["timestep"] >= min_frame)]["timestep"]:
        saved = store.load(task, int(frame))
        success = saved["success"].astype(bool)
        block = saved["distances"][np.ix_(success, ~success)]
        typical = float(block.mean())
        for flat in np.argsort(block, axis=None)[: count * 3]:
            i, j = np.unravel_index(flat, block.shape)
            found.append((float(block[i, j]) / typical, float(block[i, j]), int(frame),
                          int(saved["episodes"][success][i]), int(saved["episodes"][~success][j])))
    found.sort()
    chosen, used = [], set()
    for relative, distance, frame, s_ep, f_ep in found:
        if s_ep in used or f_ep in used:
            continue
        used.update((s_ep, f_ep))
        chosen.append({"relative_distance": relative, "distance": distance, "frame": frame,
                       "success_episode": s_ep, "failure_episode": f_ep})
        if len(chosen) == count:
            break
    return chosen


def select_divergence_events(
    store: DistanceStore, task: str, observations: pd.DataFrame, episodes: pd.DataFrame,
    config: MetricConfig, *, count: int,
) -> list[dict[str, Any]]:
    """Failed episodes with the sharpest drop in separation at their candidate divergence point."""
    separation = f"sep_k{config.separation_k}"
    events = []
    stride = int(np.diff(np.sort(observations["timestep"].unique())).min())
    for _, row in episodes[(~episodes["success"]) & episodes["diverged"]].iterrows():
        trace = observations[observations["episode"] == row["episode"]].sort_values("timestep")
        frames = trace["timestep"].to_numpy()
        values = trace[separation].to_numpy()
        at = int(row["divergence_frame"])
        position = int(np.flatnonzero(frames == at)[0])
        before = values[max(0, position - config.sustained_steps) : position]
        during = values[position : position + config.sustained_steps]
        before, during = before[~np.isnan(before)], during[~np.isnan(during)]
        if not len(before) or not len(during):
            continue
        events.append({
            "episode": int(row["episode"]), "drop": float(before.mean() - during.mean()),
            "before_frame": int(frames[max(0, position - 2)]), "frame": at,
            "after_frame": int(frames[min(len(frames) - 1, position + config.sustained_steps)]),
            "stride": stride,
        })
    events.sort(key=lambda e: -e["drop"])
    return events[:count]


def select_by_mean_separation(
    observations: pd.DataFrame, episodes: pd.DataFrame, config: MetricConfig, *, count: int, similar: bool
) -> list[dict[str, Any]]:
    """Failed episodes that stay near successes (``similar``) or separate most strongly."""
    separation = f"sep_k{config.separation_k}"
    failed = episodes[(~episodes["success"]) & episodes["mean_separation"].notna()]
    if similar:
        failed = failed[~failed["diverged"]].sort_values("mean_separation", ascending=False)
    else:
        failed = failed.sort_values("mean_separation")
    chosen = []
    for _, row in failed.head(count).iterrows():
        trace = observations[(observations["episode"] == row["episode"]) & observations[separation].notna()]
        pick = trace.loc[trace[separation].idxmax() if similar else trace[separation].idxmin()]
        chosen.append({"episode": int(row["episode"]), "mean_separation": float(row["mean_separation"]),
                       "frame": int(pick["timestep"]), "separation": float(pick[separation])})
    return chosen


def render(rows: Sequence[Mapping[str, Any]], provider: FrameProvider, path: Path, title: str, dpi: int) -> Path | None:
    """Each row is ``{"label": str, "items": [(caption, episode, frame), ...]}``; one row of 3 cameras per item."""
    if not rows:
        return None
    plt = pyplot()
    groups = max(len(row["items"]) for row in rows)
    first = provider(rows[0]["items"][0][1], rows[0]["items"][0][2])
    cameras = len(first)
    fig, axes = plt.subplots(len(rows), groups * cameras, figsize=(2.3 * groups * cameras, 2.5 * len(rows) + 0.8), squeeze=False)
    for r, row in enumerate(rows):
        for g, (caption, episode, frame) in enumerate(row["items"]):
            images = provider(episode, frame)
            for c, image in enumerate(images):
                ax = axes[r, g * cameras + c]
                ax.imshow(image)
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_title(f"{caption}\nep {episode} @ {frame}", fontsize=6, loc="left")
        axes[r, 0].set_ylabel(row["label"], fontsize=6)
        for g in range(len(row["items"]), groups):
            for c in range(cameras):
                axes[r, g * cameras + c].axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def make_comparisons(
    store: DistanceStore, task: str, observations: pd.DataFrame, timesteps: pd.DataFrame,
    episodes: pd.DataFrame, config: MetricConfig, provider: FrameProvider, out: Path,
    *, pairs: int = 4, min_frame: int = 64, dpi: int = 100,
) -> dict[str, Path]:
    """Render the four comparison figures of one task; returns the figures that had material."""
    selected: dict[str, Any] = {}
    figures: dict[str, Path] = {}

    def add(name: str, rows: list[dict[str, Any]], chosen: Any, title: str) -> None:
        selected[name] = chosen
        path = render(rows, provider, out / f"{name}.png", f"{task}: {title}", dpi)
        if path is not None:
            figures[name] = path

    identical = select_nearly_identical(store, task, timesteps, min_frame=min_frame, count=pairs)
    add("nearly_identical_opposite_outcomes",
        [{"label": f"d={p['distance']:.4f}\n({p['relative_distance']:.2f}x typical)",
          "items": [("success", p["success_episode"], p["frame"]), ("failure", p["failure_episode"], p["frame"])]}
         for p in identical],
        identical, "opposite-outcome episodes with nearly identical latents at the same frame")

    events = select_divergence_events(store, task, observations, episodes, config, count=max(1, pairs // 2))
    rows = []
    for e in events:
        for label, frame in (("before", e["before_frame"]), ("at divergence", e["frame"]), ("after", e["after_frame"])):
            mate = nearest(store, task, frame, e["episode"], True)
            items = [("failed", e["episode"], frame)]
            if mate:
                items.append((f"nearest success (d={mate[1]:.4f})", mate[0], frame))
            rows.append({"label": label, "items": items})
    add("around_candidate_divergence", rows, events, "failed episodes before / at / after a candidate divergence point")

    for name, similar, title in (
        ("failures_similar_to_successes", True, "failed episodes that stay close to successful ones"),
        ("failures_strongly_separated", False, "failed episodes that separate strongly from successes"),
    ):
        chosen = select_by_mean_separation(observations, episodes, config, count=pairs, similar=similar)
        rows = []
        for c in chosen:
            items = [("failed", c["episode"], c["frame"])]
            success_mate = nearest(store, task, c["frame"], c["episode"], True)
            if success_mate:
                items.append((f"nearest success (d={success_mate[1]:.4f})", success_mate[0], c["frame"]))
            if not similar:
                failure_mate = nearest(store, task, c["frame"], c["episode"], False)
                if failure_mate:
                    items.append((f"nearest failure (d={failure_mate[1]:.4f})", failure_mate[0], c["frame"]))
            rows.append({"label": f"sep {c['separation']:+.2f}", "items": items})
        add(name, rows, chosen, title)
    (out / "selected.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(json.dumps(selected, indent=2, default=float) + "\n", encoding="utf-8")
    return figures


class DatasetFrames:
    """Camera frames of any episode and frame, decoded from the dataset videos on demand."""

    def __init__(self, data_config: Mapping[str, Any]) -> None:
        from open_badger.data import open_lerobot_dataset

        config = copy.deepcopy(dict(data_config))
        config["source"] = {**config["source"], "episodes": None}
        config["sampling"] = {**(config.get("sampling") or {}), "observation_history_steps": 1, "action_horizon": 0}
        config.pop("latents", None)
        self.dataset = open_lerobot_dataset(config)
        self.keys = list(config["features"]["image_keys"])
        self._cache: dict[tuple[int, int], list[np.ndarray]] = {}

    def __call__(self, episode: int, frame: int) -> list[np.ndarray]:
        if (episode, frame) not in self._cache:
            start = int(self.dataset.meta.episodes[int(episode)]["dataset_from_index"])
            item = self.dataset[start + frame]
            images = []
            for key in self.keys:
                image = item[key]
                image = image[-1] if image.ndim == 4 else image
                images.append((image.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy())
            self._cache[(episode, frame)] = images
        return self._cache[(episode, frame)]
