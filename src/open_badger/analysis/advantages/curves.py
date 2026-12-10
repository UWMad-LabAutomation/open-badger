"""Value and advantage curves of chosen episodes drawn over their camera frames."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.advantages.labels import (
    GROUPS,
    job_settings,
)
from open_badger.analysis.common import DatasetFrames


def choose_episode(df: pd.DataFrame, task: str, outcome: str, override: int | None) -> int | None:
    """The configured episode, else the median-length held-out autonomous rollout of the outcome."""
    if override is not None:
        return int(override)
    s = df[(df.task == task) & (df.source == "rollout") & (df.outcome == outcome) & df.split.isin(GROUPS["unseen"])]
    lengths = s.groupby("episode").labeled_length.first().sort_values(kind="mergesort")
    return int(lengths.index[(len(lengths) - 1) // 2]) if len(lengths) else None

def choose_frames(episode_rows: pd.DataFrame, count: int) -> list[int]:
    """Evenly spaced anchors plus the onset chunk and the most extreme advantages of the first value source."""
    first = episode_rows[episode_rows.value_source == episode_rows.value_source.iloc[0]].sort_values("anchor_frame")
    frames = first.anchor_frame.to_numpy()
    picks = {int(frames[i]) for i in np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)}
    crossing = first[first.chunk_phase == "crossing"].anchor_frame
    picks |= {int(f) for f in crossing.iloc[:1]}
    picks |= {int(first.anchor_frame.iloc[first.advantage.argmin()]), int(first.anchor_frame.iloc[first.advantage.argmax()])}
    return sorted(picks)

def plot_trajectory(rows: pd.DataFrame, provider: Any, frames: list[int], title: str, path: Path, dpi: int) -> None:
    """Value and advantage curves of one episode above its camera frames at ``frames``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(rows.value_source))
    colors = plt.get_cmap("tab10")
    first = rows[rows.value_source == names[0]].sort_values("anchor_frame")
    onset = first.onset.iloc[0]
    cameras = len(provider(int(first.episode.iloc[0]), int(first.anchor_frame.iloc[0])))
    k = len(frames)
    fig = plt.figure(figsize=(max(2.3 * k, 10), 7.5 + 1.5 * cameras), constrained_layout=True)
    grid = fig.add_gridspec(2 + cameras, k, height_ratios=[3, 3, *[1.4] * cameras])
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])]
    top, bottom = axes
    top.plot(first.anchor_frame, first.mc_return, color="black", ls="--", lw=1.4, label="return G(t)")
    width = 16 / (len(names) + 1)
    for i, name in enumerate(names):
        r = rows[rows.value_source == name].sort_values("anchor_frame")
        top.plot(r.anchor_frame, r.value, marker="o", ms=3, color=colors(i), label=f"V(t) {name}")
        bottom.bar(r.anchor_frame + (i - (len(names) - 1) / 2) * width, r.advantage, width=width, color=colors(i), label=f"A(t) {name}",
                   edgecolor=["black" if t else colors(i) for t in r.terminal], linewidth=0.8)
    letters = "ABCDEFGHIJKLMNOP"
    for ax in axes:
        if not np.isnan(onset):
            ax.axvspan(onset - 16, onset + 16, color="tab:red", alpha=0.10)
            ax.axvline(onset, color="tab:red", lw=1.2, label="divergence onset (+-16)" if ax is top else None)
        ax.grid(alpha=0.25)
        for j, f in enumerate(frames):
            ax.axvline(f, color="grey", lw=0.5, alpha=0.5)
    for j, f in enumerate(frames):
        top.annotate(letters[j], (f, top.get_ylim()[1]), ha="center", va="top", fontsize=9, fontweight="bold")
    bottom.axhline(0, color="black", lw=0.8)
    top.set_ylabel("return / value")
    bottom.set_ylabel("n-step advantage")
    bottom.set_xlabel("anchor frame (bold edge: terminal chunk)")
    top.legend(fontsize=7, ncol=3, loc="lower right")
    bottom.legend(fontsize=7, ncol=3, loc="lower right")
    top.set_title(title, fontsize=10)
    episode = int(first.episode.iloc[0])
    for j, f in enumerate(frames):
        images = provider(episode, f)
        advantages = "  ".join(f"{rows[(rows.value_source == n) & (rows.anchor_frame == f)].advantage.iloc[0]:+.0f}" for n in names)
        for c in range(cameras):
            ax = fig.add_subplot(grid[2 + c, j])
            ax.imshow(images[c])
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_title(f"{letters[j]}: t={f}\nA {advantages}", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)

def stage_curves(config: Mapping[str, Any], out: Path) -> None:

    """Curves of a held-out success and failure of every configured task."""
    settings = job_settings(config)
    df = pd.read_parquet(out / "advantage_labels.parquet")
    curves = config["curves"]
    provider = DatasetFrames(settings["data_config"])
    directory = out / "curves"
    for task in curves["tasks"]:
        for outcome in ("success", "failure"):
            override = ((curves.get("episodes") or {}).get(task) or {}).get(outcome)
            episode = choose_episode(df, task, outcome, override)
            if episode is None:
                print(f"{task} {outcome}: no held-out autonomous episode")
                continue
            rows = df[df.episode == episode]
            split = rows.split.iloc[0]
            frames = choose_frames(rows, int(curves["images"]))
            onset = rows.onset.iloc[0]
            title = f"{task} {outcome}, episode {episode} ({split}, {'seen' if split == 'train' else 'held out'} by the critics), onset {onset:g}"
            stem = f"{task}_{outcome}_ep{episode}"
            plot_trajectory(rows, provider, frames, title, directory / f"{stem}.png", int(curves["dpi"]))
            rows.sort_values(["value_source", "anchor_frame"]).to_csv(directory / f"{stem}.csv", index=False)
            print(f"{stem}: {len(frames)} frames -> {directory / (stem + '.png')}")
