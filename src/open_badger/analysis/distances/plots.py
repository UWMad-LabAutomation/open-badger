"""Per-task and macro plots of the latent-distance analysis (matplotlib is imported lazily)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from open_badger.analysis.common import (
    FAILURE_COLOR,
    SUCCESS_COLOR,
    pyplot,
    save_figure,
)
from open_badger.analysis.distances.metrics import MetricConfig
from open_badger.analysis.distances.store import DistanceStore

OUTCOME_COLORS = {True: SUCCESS_COLOR, False: FAILURE_COLOR}


OUTCOME_NAMES = {True: "successful episodes", False: "failed episodes"}


def _counts_axes(plt, rows: int = 1, height: float = 3.6):
    fig, axes = plt.subplots(
        rows * 2, 1, figsize=(9, height * rows + 1.6 * rows), sharex=True,
        gridspec_kw={"height_ratios": [4, 1] * rows}, squeeze=False,
    )
    return fig, axes[:, 0]


def _group_band(ax, table: pd.DataFrame, column: str, color: str, label: str, min_n: int) -> None:
    grouped = table.groupby("timestep")[column]
    mean, count = grouped.mean(), grouped.count()
    sem = grouped.std(ddof=1) / np.sqrt(count.clip(lower=1))
    keep = count >= min_n
    x = mean.index[keep]
    ax.plot(x, mean[keep], color=color, label=f"{label} (mean, 95% CI)")
    ax.fill_between(x, (mean - 1.96 * sem)[keep], (mean + 1.96 * sem)[keep], color=color, alpha=0.2)


def _count_panel(ax, observations: pd.DataFrame) -> None:
    for outcome in (True, False):
        counts = observations[observations["success"] == outcome].groupby("timestep").size()
        ax.plot(counts.index, counts.values, color=OUTCOME_COLORS[outcome], label=OUTCOME_NAMES[outcome])
    ax.set_ylabel("episodes")
    ax.set_xlabel("frame")
    ax.legend(fontsize=7, loc="upper right")


def representative_frames(timesteps: pd.DataFrame, count: int = 4) -> list[int]:
    """Up to ``count`` suitable timesteps spread over the episode."""
    suitable = timesteps[timesteps["suitable"] == 1.0]["timestep"].to_list()
    if not suitable:
        return []
    picks = {suitable[int(round(q * (len(suitable) - 1)))] for q in np.linspace(0, 1, count)}
    return sorted(picks)


def plot_heatmaps(store: DistanceStore, task: str, frames: Sequence[int], path: Path, dpi: int) -> Path | None:
    """Distance matrices at ``frames``, successes first."""
    plt = pyplot()
    if not frames:
        return None
    fig, axes = plt.subplots(1, len(frames), figsize=(5.4 * len(frames), 4.8), squeeze=False, constrained_layout=True)
    for ax, frame in zip(axes[0], frames):
        saved = store.load(task, frame)
        success = saved["success"].astype(bool)
        order = np.lexsort((saved["episodes"], ~success))
        matrix = saved["distances"][np.ix_(order, order)]
        image = ax.imshow(matrix, cmap="viridis", interpolation="nearest")
        boundary = int(success.sum()) - 0.5
        ax.axhline(boundary, color="white", lw=0.8)
        ax.axvline(boundary, color="white", lw=0.8)
        ax.set_title(f"{task}\nframe {frame}: {int(success.sum())} success | {int((~success).sum())} failure", fontsize=8)
        ax.set_xlabel("episodes (successes, then failures)", fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.046, label="mean |dz|")
    return save_figure(fig, path, dpi)


def plot_distance_distributions(timesteps: pd.DataFrame, path: Path, dpi: int) -> Path:
    """Success-success, failure-failure and success-failure distances over time."""
    plt = pyplot()
    fig, (ax, counts) = _counts_axes(plt)
    colors = {"success_success": SUCCESS_COLOR, "failure_failure": FAILURE_COLOR, "success_failure": "#555555"}
    for name, color in colors.items():
        valid = timesteps[timesteps[f"dist_{name}_median"].notna()]
        x = valid["timestep"]
        ax.plot(x, valid[f"dist_{name}_median"], color=color, label=f"{name.replace('_', '-')} median")
        ax.fill_between(x, valid[f"dist_{name}_p25"], valid[f"dist_{name}_p75"], color=color, alpha=0.25)
        ax.fill_between(x, valid[f"dist_{name}_p5"], valid[f"dist_{name}_p95"], color=color, alpha=0.08)
        counts.plot(x, valid[f"n_pairs_{name}"], color=color)
    ax.set_ylabel("mean |dz| (bands: IQR, 5-95%)")
    ax.legend(fontsize=7)
    counts.set_yscale("log")
    counts.set_ylabel("pairs")
    counts.set_xlabel("frame")
    ax.set_title(f"{timesteps['task'].iloc[0]}: pairwise distance distributions")
    return save_figure(fig, path, dpi)


def plot_neighbor_fraction(observations: pd.DataFrame, k: int, min_n: int, path: Path, dpi: int) -> Path:
    """Success fraction of the ``k`` nearest neighbors over time, by query outcome."""
    plt = pyplot()
    fig, (ax, counts) = _counts_axes(plt)
    for outcome in (True, False):
        subset = observations[observations["success"] == outcome]
        _group_band(ax, subset, f"frac_success_k{k}", OUTCOME_COLORS[outcome], OUTCOME_NAMES[outcome], min_n)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.set_ylabel(f"success fraction of {k} nearest")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    ax.set_title(f"{observations['task'].iloc[0]}: neighbor success fraction by query outcome")
    _count_panel(counts, observations)
    return save_figure(fig, path, dpi)


def plot_entropy(observations: pd.DataFrame, k: int, min_n: int, path: Path, dpi: int) -> Path:
    """Outcome entropy of the ``k`` nearest neighbors over time, by query outcome."""
    plt = pyplot()
    fig, (ax, counts) = _counts_axes(plt)
    for outcome in (True, False):
        subset = observations[observations["success"] == outcome]
        _group_band(ax, subset, f"entropy_k{k}", OUTCOME_COLORS[outcome], OUTCOME_NAMES[outcome], min_n)
    ax.set_ylabel(f"outcome entropy, k={k} (bits)")
    ax.legend(fontsize=7)
    ax.set_title(f"{observations['task'].iloc[0]}: neighbor outcome entropy")
    _count_panel(counts, observations)
    return save_figure(fig, path, dpi)


def plot_separability(timesteps: pd.DataFrame, config: MetricConfig, path: Path, dpi: int) -> Path:
    """kNN AUROC, balanced accuracy and separation AUROC over time."""
    plt = pyplot()
    fig, (ax, counts) = _counts_axes(plt)
    k, sk = config.headline_k, config.separation_k
    for column, label, style in (
        (f"knn_auroc_k{k}", f"kNN failure-fraction AUROC (k={k})", "-"),
        (f"separation_auroc_k{sk}", f"separation-score AUROC (k={sk})", "-"),
        (f"balanced_accuracy_k{k}", f"balanced accuracy, majority vote (k={k})", "--"),
        (f"balanced_accuracy_prior_corrected_k{k}", f"balanced accuracy, prior-corrected (k={k})", ":"),
    ):
        ax.plot(timesteps["timestep"], timesteps[column], style, label=label)
    ax.axhline(0.5, color="gray", lw=0.6)
    unsuitable = timesteps[timesteps["suitable"] != 1.0]["timestep"]
    stride = int(np.diff(timesteps["timestep"]).min()) if len(timesteps) > 1 else 16
    for frame in unsuitable:
        ax.axvspan(frame - stride / 2, frame + stride / 2, color="gray", alpha=0.15, lw=0)
    ax.set_ylabel("outcome discrimination")
    ax.text(0.99, 0.02, "gray: unsuitable (one outcome too rare)", transform=ax.transAxes, ha="right", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    ax.set_title(f"{timesteps['task'].iloc[0]}: outcome separability (leave-one-episode-out)")
    counts.plot(timesteps["timestep"], timesteps["n_success"], color=SUCCESS_COLOR, label="successes")
    counts.plot(timesteps["timestep"], timesteps["n_failure"], color=FAILURE_COLOR, label="failures")
    counts.axhline(config.min_per_class, color="gray", lw=0.6, ls=":")
    counts.legend(fontsize=6, loc="upper right")
    counts.set_ylabel("episodes")
    counts.set_xlabel("frame")
    return save_figure(fig, path, dpi)


def plot_population(timesteps: pd.DataFrame, path: Path, dpi: int) -> Path:
    """Active successful and failed episodes and their share over time."""
    plt = pyplot()
    fig, (ax, share) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    ax.plot(timesteps["timestep"], timesteps["n_success"], color=SUCCESS_COLOR, label="active successful")
    ax.plot(timesteps["timestep"], timesteps["n_failure"], color=FAILURE_COLOR, label="active failed")
    ax.set_ylabel("active episodes")
    ax.legend(fontsize=7)
    ax.set_title(f"{timesteps['task'].iloc[0]}: active episodes (successes end at first success)")
    share.plot(timesteps["timestep"], timesteps["failure_fraction"], color=FAILURE_COLOR)
    share.set_ylabel("failure share")
    share.set_xlabel("frame")
    share.set_ylim(0, 1)
    return save_figure(fig, path, dpi)


def plot_separation(observations: pd.DataFrame, k: int, min_n: int, path: Path, dpi: int) -> Path:
    """Signed separation over time, by query outcome."""
    plt = pyplot()
    fig, (ax, counts) = _counts_axes(plt)
    for outcome in (True, False):
        subset = observations[observations["success"] == outcome]
        _group_band(ax, subset, f"sep_k{k}", OUTCOME_COLORS[outcome], OUTCOME_NAMES[outcome], min_n)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel(f"signed separation, k={k}")
    ax.text(0.99, 0.02, "+: nearer successes, -: nearer failures", transform=ax.transAxes, ha="right", fontsize=7)
    ax.legend(fontsize=7)
    ax.set_title(f"{observations['task'].iloc[0]}: signed separation score")
    _count_panel(counts, observations)
    return save_figure(fig, path, dpi)


def plot_episode_traces(observations: pd.DataFrame, config: MetricConfig, path: Path, dpi: int) -> Path:
    """Per-episode traces of the neighbor fractions, entropy, nearest distances and separation."""
    plt = pyplot()
    k, sk = config.headline_k, config.separation_k
    panels = [
        (f"frac_success_k{k}", f"neighbor success fraction (k={k})"),
        (f"frac_failure_k{k}", f"neighbor failure fraction (k={k})"),
        (f"entropy_k{k}", f"neighbor outcome entropy (k={k})"),
        ("d_nearest_success", "distance to nearest successful episode"),
        ("d_nearest_failure", "distance to nearest failed episode"),
        (f"sep_k{sk}", f"signed separation (k={sk})"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for ax, (column, title) in zip(axes.ravel(), panels):
        for outcome in (True, False):
            subset = observations[observations["success"] == outcome]
            for _, episode in subset.groupby("episode"):
                ax.plot(episode["timestep"], episode[column], color=OUTCOME_COLORS[outcome], alpha=0.12, lw=0.7)
            ax.plot(subset.groupby("timestep")[column].mean(), color=OUTCOME_COLORS[outcome], lw=2,
                    label=f"{OUTCOME_NAMES[outcome]} (n={subset['episode'].nunique()})")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("frame")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{observations['task'].iloc[0]}: individual episode traces (thick: mean over active episodes)")
    return save_figure(fig, path, dpi)


def plot_divergence(episodes: pd.DataFrame, stride: int, path: Path, dpi: int) -> Path:
    """Distribution of candidate divergence and recovery frames, by outcome."""
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for outcome in (False, True):
        group = episodes[episodes["success"] == outcome]
        diverged = group[group["diverged"]]
        label = f"{OUTCOME_NAMES[outcome]}: {len(diverged)}/{len(group)} diverge"
        if len(diverged):
            top = int(max(diverged["divergence_frame"].max(), stride)) + stride
            bins = np.arange(0, top + stride, stride)
            axes[0].hist(diverged["divergence_frame"], bins=bins, alpha=0.55, color=OUTCOME_COLORS[outcome], label=label)
            axes[1].hist(diverged["frames_to_end_from_divergence"].astype(float), bins=20, alpha=0.55,
                         color=OUTCOME_COLORS[outcome], label=label)
        else:
            axes[0].plot([], [], color=OUTCOME_COLORS[outcome], label=label)
    axes[0].set_xlabel("candidate divergence frame")
    axes[1].set_xlabel("frames from divergence to episode end")
    axes[0].set_ylabel("episodes")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{episodes['task'].iloc[0]}: candidate divergence points (successful episodes are the null baseline)")
    return save_figure(fig, path, dpi)


def plot_same_vs_opposite(observations: pd.DataFrame, min_n: int, path: Path, dpi: int) -> Path:
    """Nearest same-outcome against nearest opposite-outcome distance."""
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, outcome in zip(axes, (True, False)):
        subset = observations[observations["success"] == outcome]
        _group_band(ax, subset, "d_nearest_same", "#2166ac", "nearest same-outcome episode", min_n)
        _group_band(ax, subset, "d_nearest_opposite", "#d6604d", "nearest opposite-outcome episode", min_n)
        ax.set_title(f"queries from {OUTCOME_NAMES[outcome]} (n={subset['episode'].nunique()})", fontsize=9)
        ax.set_xlabel("frame")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("mean |dz| to nearest neighbor")
    fig.suptitle(f"{observations['task'].iloc[0]}: same- versus opposite-outcome nearest distance")
    return save_figure(fig, path, dpi)


def plot_macro(timesteps: dict[str, pd.DataFrame], macro: pd.DataFrame, config: MetricConfig, path: Path, dpi: int) -> Path:
    """Separation AUROC of every task and the macro mean over time."""
    plt = pyplot()
    column = f"separation_auroc_k{config.separation_k}"
    fig, (ax, counts) = _counts_axes(plt, height=4.2)
    for task, table in timesteps.items():
        ax.plot(table["timestep"], table[column], lw=0.9, alpha=0.7, label=task)
    ax.plot(macro["timestep"], macro[column], color="black", lw=2.2, label="macro mean (suitable tasks)")
    ax.axhline(0.5, color="gray", lw=0.6)
    ax.set_ylabel("separation-score AUROC")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6, ncol=2)
    ax.set_title("Outcome separability per task and macro-averaged")
    counts.plot(macro["timestep"], macro["n_tasks_valid"], color="black")
    counts.set_ylabel("tasks")
    counts.set_xlabel("frame")
    return save_figure(fig, path, dpi)


def task_plots(
    store: DistanceStore,
    task: str,
    observations: pd.DataFrame,
    timesteps: pd.DataFrame,
    episodes: pd.DataFrame,
    config: MetricConfig,
    out: Path,
    *,
    dpi: int = 110,
    min_n: int = 3,
    heatmap_frames: int = 4,
) -> dict[str, Path]:
    """Every per-task figure; returns their paths."""
    k, sk = config.headline_k, config.separation_k
    stride = int(np.diff(timesteps["timestep"]).min()) if len(timesteps) > 1 else 16
    paths = {
        "distance_heatmaps": plot_heatmaps(store, task, representative_frames(timesteps, heatmap_frames), out / "01_distance_heatmaps.png", dpi),
        "distance_distributions": plot_distance_distributions(timesteps, out / "02_distance_distributions.png", dpi),
        "neighbor_success_fraction": plot_neighbor_fraction(observations, k, min_n, out / "03_neighbor_success_fraction.png", dpi),
        "neighbor_entropy": plot_entropy(observations, k, min_n, out / "04_neighbor_entropy.png", dpi),
        "separability": plot_separability(timesteps, config, out / "05_separability.png", dpi),
        "population": plot_population(timesteps, out / "06_population.png", dpi),
        "signed_separation": plot_separation(observations, sk, min_n, out / "07_signed_separation.png", dpi),
        "episode_traces": plot_episode_traces(observations, config, out / "08_episode_traces.png", dpi),
        "divergence": plot_divergence(episodes, stride, out / "09_divergence.png", dpi),
        "same_vs_opposite": plot_same_vs_opposite(observations, min_n, out / "10_same_vs_opposite.png", dpi),
    }
    return {name: path for name, path in paths.items() if path is not None}
