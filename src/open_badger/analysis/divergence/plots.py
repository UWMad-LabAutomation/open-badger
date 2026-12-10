"""Figures of the token-level divergence analysis, regenerated from saved statistics only.

Curves are always drawn unsmoothed; smoothed copies are separate supplementary files. Heatmaps come
in a consistent version (one colour scale for every timestep of a task) and a fine version (each
timestep scaled to its own range, with tokens significant at that timestep marked).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from open_badger.analysis.common import (
    FAILURE_COLOR,
    SUCCESS_COLOR,
    pyplot,
    save_figure,
)
from open_badger.analysis.divergence.state import StateChannels
from open_badger.analysis.divergence.temporal import (
    TemporalConfig,
    fwer_adjusted,
    load_series,
    moving_average,
)

CAMERA_LABELS = ("agentview left", "agentview right", "eye in hand")


def _limit(values: np.ndarray, percentile: float) -> float:
    finite = np.abs(values[np.isfinite(values)])
    return float(np.percentile(finite, percentile)) if finite.size else 1.0


def _band(series, name: str, low: int = 1, high: int = 2) -> tuple[np.ndarray, np.ndarray] | None:
    key = f"{name}_null_quantiles"
    if key not in series.arrays:
        return None
    q = series.arrays[key]  # [T, Q, K]
    return q[:, low], q[:, high]


# ---- heatmaps ---------------------------------------------------------------------------------


def _heatmap_figure(plt, grids: np.ndarray, vlim: float, title: str, dots: np.ndarray | None, cameras: int, tubelets: int):
    fig, axes = plt.subplots(tubelets, cameras, figsize=(3.3 * cameras, 3.1 * tubelets + 0.6), squeeze=False)
    image = None
    for c in range(cameras):
        for t in range(tubelets):
            ax = axes[t, c]
            image = ax.imshow(grids[c, t], cmap="RdBu_r", vmin=-vlim, vmax=vlim, interpolation="nearest")
            if dots is not None:
                ys, xs = np.nonzero(dots[c, t])
                ax.scatter(xs, ys, s=6, c="k", marker=".")
            ax.set_xticks([])
            ax.set_yticks([])
            if t == 0:
                ax.set_title(CAMERA_LABELS[c] if cameras == 3 else f"camera {c}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"tubelet {t}" + (" (older)" if t == 0 else " (newer)"), fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.colorbar(image, ax=axes, shrink=0.8, label="relative divergence (SF - within) / within")
    return fig


def plot_heatmaps(setup, series, p_step, path: Path, every: int) -> list[Path]:
    """Token maps of the relative divergence at every ``every``-th timestep."""
    plt = pyplot()
    geometry = setup.geometry
    rel = series.arrays["rel_div"]
    consistent = _limit(rel, 99.5)
    out = []
    for index in np.flatnonzero(series.eligible)[:: max(1, every)]:
        grids = geometry.grids(rel[index])
        frame = int(series.frames[index])
        info = f"{series.task}  frame {frame}  ({series.n_success[index]} successes, {series.n_failure[index]} failures)"
        for name, vlim, dots in (
            ("consistent", consistent, None),
            ("fine", _limit(rel[index], 99), geometry.grids((p_step[index] < setup.temporal.alpha).astype(float)) > 0),
        ):
            fig = _heatmap_figure(plt, grids, max(vlim, 1e-12), f"{info}\n{name} scale +/-{vlim:.3g}", dots,
                                  len(geometry.cameras), geometry.temporal)
            out.append(save_figure(fig, path / name / f"t{frame:05d}.png", int(setup.config["plots"]["dpi"])))
    return out


def animate_heatmaps(setup, series, path: Path) -> list[Path]:
    """GIF animations of the token maps over time."""
    from matplotlib import animation

    plt = pyplot()
    geometry = setup.geometry
    rel = series.arrays["rel_div"]
    indices = np.flatnonzero(series.eligible)
    out = []
    for name in ("consistent", "fine"):
        vlim = _limit(rel, 99.5) if name == "consistent" else None
        fig, axes = plt.subplots(geometry.temporal, len(geometry.cameras), figsize=(3.0 * len(geometry.cameras), 3.0 * geometry.temporal + 0.5), squeeze=False)
        images = []
        for c in range(len(geometry.cameras)):
            for t in range(geometry.temporal):
                ax = axes[t, c]
                images.append((c, t, ax.imshow(np.zeros((geometry.rows, geometry.cols)), cmap="RdBu_r", vmin=-1, vmax=1)))
                ax.set_xticks([])
                ax.set_yticks([])
        title = fig.suptitle("")

        def update(i, indices=indices, images=images, vlim=vlim, title=title, name=name):
            index = indices[i]
            grids = geometry.grids(rel[index])
            limit = vlim if vlim is not None else max(_limit(rel[index], 99), 1e-12)
            for c, t, image in images:
                image.set_data(grids[c, t])
                image.set_clim(-limit, limit)
            title.set_text(f"{series.task}  frame {int(series.frames[index])}  {name} scale +/-{limit:.3g}")
            return [image for _, _, image in images]

        film = animation.FuncAnimation(fig, update, frames=len(indices), blit=False)
        target = path / f"relative_divergence_{name}.gif"
        target.parent.mkdir(parents=True, exist_ok=True)
        film.save(target, writer=animation.PillowWriter(fps=4))
        plt.close(fig)
        out.append(target)
    return out


def plot_timestep_token(setup, series, p_task, path: Path) -> list[Path]:
    """Timestep-by-token images of the relative divergence and its z-score."""
    plt = pyplot()
    geometry = setup.geometry
    out = []
    for name, matrix, label in (("relative_divergence", series.arrays["rel_div"], "relative divergence"),
                                ("z_score", series.arrays["rel_div_z"], "z vs permutation null")):
        fig, ax = plt.subplots(figsize=(14, 5))
        limit = max(_limit(matrix, 99.5), 1e-12)
        extent = (-0.5, matrix.shape[1] - 0.5, series.frames[-1] + 8, series.frames[0] - 8)
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=extent, interpolation="nearest")
        group_size = geometry.rows * geometry.cols
        for boundary in range(1, matrix.shape[1] // group_size):
            ax.axvline(boundary * group_size - 0.5, color="k", lw=1.2 if boundary % geometry.temporal == 0 else 0.4)
        ax.set_xlabel("token index (camera, tubelet, row, column)")
        ax.set_ylabel("frame")
        ax.set_title(f"{series.task}: {label}, every token at every eligible timestep (gaps: too few of one outcome)")
        fig.colorbar(image, ax=ax, label=label)
        out.append(save_figure(fig, path / f"timestep_by_token_{name}.png", int(setup.config["plots"]["dpi"])))
    return out


# ---- curves -----------------------------------------------------------------------------------


def _curve_panel(ax, series, name: str, k: int, p_task, label: str, alpha: float, ci: bool = True) -> None:
    frames, y = series.frames, series.arrays[name][:, k]
    band = _band(series, name)
    if band is not None:
        ax.fill_between(frames, band[0][:, k], band[1][:, k], color="0.8", label="label-shuffle 95%")
    if ci and f"{name}_ci_lo" in series.arrays:
        ax.fill_between(frames, series.arrays[f"{name}_ci_lo"][:, k], series.arrays[f"{name}_ci_hi"][:, k], color="C0", alpha=0.25, label="episode bootstrap CI")
    ax.plot(frames, y, color="C0", lw=1.0, marker=".", ms=3, label="observed")
    flagged = np.flatnonzero(p_task[:, k] < alpha)
    ax.scatter(frames[flagged], y[flagged], s=14, color=FAILURE_COLOR, zorder=3, label=f"FWER < {alpha}")
    ax.axhline(0.0, color="k", lw=0.4)
    ax.set_title(label, fontsize=8)


def _tidy_legend(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)


def plot_token_curves(setup, series, p_task, table_rank: np.ndarray, path: Path) -> list[Path]:
    """Relative divergence over time of the most consistently informative tokens, raw and smoothed."""
    plt = pyplot()
    dpi = int(setup.config["plots"]["dpi"])
    top = table_rank[: int(setup.config["plots"]["curve_tokens"])]
    geometry = setup.geometry
    cols = 4
    rows = int(np.ceil(len(top) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows + 0.5), sharex=True, squeeze=False)
    for ax, k in zip(axes.ravel(), top):
        camera, tubelet, row, col = geometry.locate(int(k))
        _curve_panel(ax, series, "rel_div", int(k), p_task, f"token {k}: cam {camera} tubelet {tubelet} row {row} col {col}", setup.temporal.alpha)
    for ax in axes.ravel()[len(top):]:
        ax.axis("off")
    _tidy_legend(fig, axes[0, 0])
    fig.supxlabel("frame")
    fig.supylabel("relative divergence")
    out = [save_figure(fig, path / "token_curves.png", dpi)]
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), sharex=True, squeeze=False)
    window = setup.temporal.smooth_window
    for ax, k in zip(axes.ravel(), top):
        y = series.arrays["rel_div"][:, int(k)]
        ax.plot(series.frames, y, color="C0", alpha=0.35, lw=0.8, label="unsmoothed")
        ax.plot(series.frames, moving_average(y, window), color="C0", lw=1.6, label=f"moving average ({window})")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(f"token {k}", fontsize=8)
    fig.suptitle("Supplementary: smoothed relative divergence (the unsmoothed curves are in token_curves.png)", fontsize=9)
    out.append(save_figure(fig, path / "token_curves_smoothed.png", dpi))
    return out


def plot_state_curves(setup, series, p_task, path: Path) -> list[Path]:
    """Relative divergence over time of the state dimensions, groups and motion channels."""
    plt = pyplot()
    dpi = int(setup.config["plots"]["dpi"])
    channels = StateChannels([int(d) for d in setup.config["state"]["deltas"]])
    names = list(channels.names)
    groups: dict[str, list[str]] = {"state_dimensions": names[:16], "state_groups": names[16:23]}
    for delta in channels.deltas:
        groups[f"state_motion_d{delta}"] = [n for n in names if n.startswith(f"d{delta}/")]
    out = []
    for title, members in groups.items():
        cols = 4
        rows = int(np.ceil(len(members) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.7 * rows + 0.5), sharex=True, squeeze=False)
        for ax, name in zip(axes.ravel(), members):
            _curve_panel(ax, series, "rel_div", names.index(name), p_task, f"{name} [{channels.units()[name]}]", setup.temporal.alpha)
        for ax in axes.ravel()[len(members):]:
            ax.axis("off")
        _tidy_legend(fig, axes[0, 0])
        fig.supxlabel("frame")
        fig.supylabel("relative divergence")
        fig.suptitle(f"{series.task}: {title}", fontsize=10)
        out.append(save_figure(fig, path / f"{title}.png", dpi))
    return out


# ---- joint, noise floor, composition ----------------------------------------------------------


def _alpha_names(alphas: Sequence[float]) -> list[str]:
    return [
        "state only (alpha=0)" if a == 0 else "visual only (alpha=1)" if a == 1 else f"combined alpha={a:g}" for a in alphas
    ]


def plot_auroc(setup, joint, path: Path) -> list[Path]:
    """AUROC over time of the visual, state and joint channels."""
    plt = pyplot()
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    names = _alpha_names(alphas)
    variants = [v for v in ("complete", "informative") if f"{v}__auroc" in joint.arrays]
    fig, axes = plt.subplots(1, len(variants), figsize=(6.5 * len(variants), 4), squeeze=False, sharey=True)
    for ax, variant in zip(axes[0], variants):
        auroc = joint.arrays[f"{variant}__auroc"]
        quantiles = joint.arrays.get(f"{variant}__auroc_null_quantiles")
        if quantiles is not None:
            mid = alphas.index(0.5) if 0.5 in alphas else 0
            ax.fill_between(joint.frames, quantiles[:, 1, mid], quantiles[:, 2, mid], color="0.85", label="label-shuffle 95% (alpha=0.5)")
        for k, (alpha, name) in enumerate(zip(alphas, names)):
            ax.plot(joint.frames, auroc[:, k], marker=".", ms=3, lw=1.0, label=name)
        ax.axhline(0.5, color="k", lw=0.5)
        subtitle = "all training episodes" if variant == "complete" else "held-out half B, tokens chosen on half A"
        ax.set_title(f"{joint.task}: failure AUROC, {'complete visual' if variant == 'complete' else 'informative tokens'}\n({subtitle})", fontsize=9)
        ax.set_xlabel("frame")
    axes[0, 0].set_ylabel("leave-one-out AUROC (mean-distance discriminant)")
    axes[0, -1].legend(fontsize=7)
    return [save_figure(fig, path / "auroc_visual_state_combined.png", int(setup.config["plots"]["dpi"]))]


def plot_noise_floor(setup, joint, state, tokens, p_task_tokens, top_token: int, path: Path) -> list[Path]:
    """Observed statistics against their permutation noise floor."""
    plt = pyplot()
    names = list(StateChannels([int(d) for d in setup.config["state"]["deltas"]]).names)
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    panels = []
    if "complete__rel_div" in joint.arrays:
        panels.append(("complete visual", joint, "complete__", alphas.index(1.0)))
    if state is not None:
        panels.append(("state vector", state, "", names.index("vector_proper")))
    if tokens is not None:
        panels.append((f"token {top_token}", tokens, "", top_token))
    fig, axes = plt.subplots(2, len(panels), figsize=(5.2 * len(panels), 6.5), squeeze=False, sharex=True)
    for col, (label, series, prefix, k) in enumerate(panels):
        for row, stat in enumerate(("rel_div", "auroc")):
            ax = axes[row, col]
            key = f"{prefix}{stat}"
            band99 = (series.arrays[f"{key}_null_quantiles"][:, 0, k], series.arrays[f"{key}_null_quantiles"][:, 3, k])
            band95 = (series.arrays[f"{key}_null_quantiles"][:, 1, k], series.arrays[f"{key}_null_quantiles"][:, 2, k])
            ax.fill_between(series.frames, *band99, color="0.88", label="label-shuffle 99%")
            ax.fill_between(series.frames, *band95, color="0.7", label="label-shuffle 95%")
            ax.plot(series.frames, series.arrays[key][:, k], color="C3", marker=".", ms=3, lw=1.0, label="observed")
            ax.set_title(f"{label}: {'relative divergence' if stat == 'rel_div' else 'failure AUROC'}", fontsize=9)
            ax.axhline(0.0 if stat == "rel_div" else 0.5, color="k", lw=0.4)
    axes[1, 0].set_xlabel("frame")
    _tidy_legend(fig, axes[0, 0])
    fig.suptitle(f"{joint.task}: observed divergence against the shuffled-label noise floor", fontsize=10)
    return [save_figure(fig, path / "observed_vs_noise_floor.png", int(setup.config["plots"]["dpi"]))]


def plot_composition(setup, joint, state, path: Path) -> list[Path]:
    """Outcome composition of the nearest neighbors over time."""
    plt = pyplot()
    k_name = setup.options.headline_knn
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    sources = []
    for variant in ("complete", "informative"):
        if f"{variant}__nn_fail_given_fail_k{k_name}" in joint.arrays:
            sources.append((f"{variant} visual" + (" (held-out half B)" if variant == "informative" else ""), joint, f"{variant}__", alphas.index(1.0)))
    if f"complete__nn_fail_given_fail_k{k_name}" in joint.arrays:
        sources.append(("state vector", joint, "complete__", alphas.index(0.0)))
    if not sources:
        return []
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 3.8), squeeze=False, sharey=True)
    for ax, (label, series, prefix, k) in zip(axes[0], sources):
        ax.plot(series.frames, series.arrays[f"{prefix}nn_fail_given_fail_k{k_name}"][:, k], color=FAILURE_COLOR, marker=".", ms=3, label="failure queries")
        ax.plot(series.frames, series.arrays[f"{prefix}nn_fail_given_success_k{k_name}"][:, k], color=SUCCESS_COLOR, marker=".", ms=3, label="success queries")
        base = series.n_failure / np.maximum(1, series.n_failure + series.n_success)
        ax.plot(series.frames, base, color="k", ls="--", lw=0.8, label="all-failure base rate")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("frame")
    axes[0, 0].set_ylabel(f"fraction of {k_name} nearest neighbours that failed")
    axes[0, 0].legend(fontsize=7)
    return [save_figure(fig, path / "neighbor_composition.png", int(setup.config["plots"]["dpi"]))]


def plot_population(setup, series, path: Path) -> list[Path]:
    """Active successes and failures over time."""
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(series.frames, series.n_success, color=SUCCESS_COLOR, label="successes")
    ax.plot(series.frames, series.n_failure, color=FAILURE_COLOR, label="failures")
    ax.axhline(setup.options.min_per_class, color="k", ls="--", lw=0.8, label="minimum per outcome")
    ax.set_xlabel("frame")
    ax.set_ylabel("episodes still active")
    ax.set_title(f"{series.task}: population per outcome (timesteps below the minimum are excluded)", fontsize=9)
    ax.legend(fontsize=8)
    return [save_figure(fig, path / "population.png", int(setup.config["plots"]["dpi"]))]


def plot_overlay(setup, series, selection: dict[str, np.ndarray], plan, path: Path) -> list[Path]:
    """Camera frames of one success and one failure with the informative tokens drawn over them."""
    import copy

    from matplotlib.patches import Rectangle

    from open_badger.analysis.common import DatasetFrames

    plt = pyplot()
    config = copy.deepcopy(dict(setup.data_config))
    config["source"] = {**config["source"], "root": str(setup.dataset_root)}
    provider = DatasetFrames(config)
    geometry = setup.geometry
    eligible_frames = series.frames[series.eligible]
    if len(eligible_frames) == 0:
        return []
    picks = sorted({int(eligible_frames[int(i)]) for i in np.linspace(0, len(eligible_frames) - 1, 3)})
    weights, directions = selection["weights"], np.zeros(geometry.count)
    directions[selection["tokens"]] = selection["direction"]
    top = weights.max() or 1.0
    out = []
    for frame in picks:
        positions = plan.active(frame)
        success = [i for i in positions if plan.success[i]]
        failure = [i for i in positions if not plan.success[i]]
        if not success or not failure:
            continue
        fig, axes = plt.subplots(2, len(geometry.cameras), figsize=(4.2 * len(geometry.cameras), 8.2), squeeze=False)
        for row, (label, position) in enumerate((("success", success[0]), ("failure", failure[0]))):
            images = provider(plan.episodes[position], frame)
            for c in range(len(geometry.cameras)):
                ax = axes[row, c]
                ax.imshow(images[c])
                height, width = images[c].shape[:2]
                for k in selection["tokens"]:
                    cam, _, r, q = geometry.locate(int(k))
                    if cam != c:
                        continue
                    color = FAILURE_COLOR if directions[k] > 0 else SUCCESS_COLOR
                    ax.add_patch(Rectangle((q * width / geometry.cols, r * height / geometry.rows), width / geometry.cols, height / geometry.rows,
                                           fill=True, facecolor=color, edgecolor=color, alpha=0.15 + 0.5 * weights[k] / top, lw=0.5))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{label}, episode {plan.episodes[position]}, {CAMERA_LABELS[c] if len(geometry.cameras) == 3 else c}", fontsize=8)
        fig.suptitle(f"{plan.task} frame {frame}: informative tokens (red: failure-like, green: success-like; opacity ~ weight)", fontsize=9)
        out.append(save_figure(fig, path / f"informative_tokens_t{frame:05d}.png", int(setup.config["plots"]["dpi"])))
    return out


# ---- driver -----------------------------------------------------------------------------------


def _task_series(store, task: str):
    return load_series(store, task) if store.frames(task) else None


def make_all_plots(setup, args) -> None:
    """Every configured figure of every task, plus the macro AUROC."""
    kinds = set(args.only or setup.config["plots"]["kinds"])
    cfg: TemporalConfig = setup.temporal
    root = setup.output / "plots"
    plots_cfg = setup.config["plots"]
    macro: dict[str, Any] = {}
    for plan in setup.plans:
        task_dir = root / plan.task
        visual, state, joint = (_task_series(s, plan.task) for s in (setup.visual, setup.state, setup.joint))
        if visual is None:
            print(f"[{plan.task}] no visual statistics; skipping")
            continue
        has_stats = "rel_div_z" in visual.arrays
        p_step = p_task = rank = None
        if has_stats:
            p_step, p_task = fwer_adjusted(visual.arrays["rel_div_z"], visual.arrays["rel_div_max_abs_z_perm"], visual.eligible)
            score = np.nan_to_num((p_task < cfg.alpha).mean(0), nan=0.0) + 1e-6 * np.nan_to_num(np.nanmean(np.abs(visual.arrays["rel_div_z"]), 0))
            rank = np.argsort(-score)
        if "population" in kinds:
            plot_population(setup, visual, task_dir)
        if has_stats and "heatmaps" in kinds:
            plot_heatmaps(setup, visual, p_step, task_dir / "heatmaps", int(plots_cfg["heatmap_every"]))
        if has_stats and "animations" in kinds and plots_cfg.get("animate", True):
            animate_heatmaps(setup, visual, task_dir / "animations")
        if has_stats and "timestep_token" in kinds:
            plot_timestep_token(setup, visual, p_task, task_dir)
        if has_stats and "token_curves" in kinds:
            plot_token_curves(setup, visual, p_task, rank, task_dir)
        if state is not None and "rel_div_z" in state.arrays:
            _, state_p_task = fwer_adjusted(state.arrays["rel_div_z"], state.arrays["rel_div_max_abs_z_perm"], state.eligible)
            if "state_curves" in kinds:
                plot_state_curves(setup, state, state_p_task, task_dir)
        if joint is not None:
            if "auroc" in kinds:
                plot_auroc(setup, joint, task_dir)
            if "composition" in kinds:
                plot_composition(setup, joint, state, task_dir)
            if "noise_floor" in kinds and has_stats:
                plot_noise_floor(setup, joint, state, visual, p_task, int(rank[0]), task_dir)
            macro[plan.task] = joint
        selection_path = setup.output / "selection" / f"{plan.task}.npz"
        if "overlay" in kinds and plots_cfg.get("frames_overlay", True) and selection_path.is_file():
            with np.load(selection_path) as saved:
                plot_overlay(setup, visual, {k: saved[k] for k in saved.files}, plan, task_dir)
        print(f"[{plan.task}] plots written under {task_dir}", flush=True)
    if macro and "auroc" in kinds:
        _macro_auroc(setup, macro, root / "macro")


def _macro_auroc(setup, joint_by_task: dict[str, Any], path: Path) -> None:
    plt = pyplot()
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    names = _alpha_names(alphas)
    fig, ax = plt.subplots(figsize=(7, 4))
    frames = sorted({int(f) for s in joint_by_task.values() for f in s.frames[s.eligible]})
    for k, name in enumerate(names):
        mean = []
        for frame in frames:
            values = [s.arrays["complete__auroc"][list(s.frames).index(frame), k] for s in joint_by_task.values()
                      if frame in s.frames and "complete__auroc" in s.arrays]
            mean.append(np.nanmean(values) if values and np.isfinite(values).any() else np.nan)
        ax.plot(frames, mean, marker=".", ms=3, lw=1.0, label=name)
    ax.axhline(0.5, color="k", lw=0.5)
    ax.set_xlabel("frame")
    ax.set_ylabel("failure AUROC, mean over tasks with enough episodes")
    ax.set_title("Visual-only, state-only and combined (complete visual representation)", fontsize=9)
    ax.legend(fontsize=7)
    save_figure(fig, path / "auroc_macro.png", int(setup.config["plots"]["dpi"]))
