"""Consolidated tables, figures and REPORT.md of the all-episode, three-population divergence analysis.

Everything is rebuilt from the saved statistics and the temporal/reference tables; nothing is recomputed.
The three channel families are the joint channels ``alpha = 1`` (full-representation visual distance),
``alpha = 0`` (proprioceptive state and state motion) and ``alpha = 0.5`` (their equal mixture).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.common import (
    FAILURE_COLOR,
    SUCCESS_COLOR,
    correlation,
    pyplot,
    save_figure,
)
from open_badger.analysis.divergence.populations import GROUPS, SETS, speed_summary
from open_badger.analysis.divergence.temporal import load_series

HUMAN_COLOR = "#2166ac"
FAMILIES = {"visual": 1.0, "joint": 0.5, "state": 0.0}
DISTRIBUTIONS = (
    ("SS", "complete__mean_ss", "complete__pair_std_ss"), ("FF", "complete__mean_ff", "complete__pair_std_ff"),
    ("SF", "complete__mean_sf", "complete__pair_std_sf"), ("HS", "ref__mean_hs", "ref__pair_std_hs"),
    ("HF", "ref__mean_hf", "ref__pair_std_hf"), ("HH", "hh__mean_hh", "hh__pair_std_hh"),
)
SUMMARY_COLUMNS = ("n_eligible", "n_significant", "fraction_significant", "first_reliable_frame", "first_sustained_frame",
                   "peak_frame", "peak_rel_div", "peak_z", "peak_auroc", "final_rel_div", "mean_auroc", "recovered", "recovery_frame")


def alpha_index(alphas: list[float], alpha: float) -> int:
    """Index of the joint weight nearest ``alpha``."""
    return int(np.argmin(np.abs(np.asarray(alphas) - alpha)))


def _value(series, key: str, t: int, k: int) -> float:
    array = series.arrays.get(key)
    return float(array[t, k]) if array is not None else float("nan")


def attrition_table(setup) -> pd.DataFrame:
    """Active episodes of each group at every timestep of every task."""
    rows = []
    for plan in setup.plans:
        for frame in plan.timesteps:
            active = plan.active(frame)
            row = {"task": plan.task, "frame": frame}
            for name in SETS:
                members = set(plan.rollouts(name == "train")) | set(plan.humans(name == "train"))
                for g in GROUPS:
                    row[f"{name}_n_{g}"] = sum(1 for i in active if i in members and plan.groups[i] == g)
            rows.append(row)
    return pd.DataFrame(rows)


def speed_table(setup) -> pd.DataFrame:
    """Episode-length statistics of every task and group."""
    return pd.DataFrame([{"task": p.task, "group": g, **v} for p in setup.plans for g, v in speed_summary(p).items()])


def distribution_table(setup, name: str) -> pd.DataFrame:
    """Mean and spread of the HH, SS, FF, HS, HF and SF distances of one set over time."""
    view = setup.view(name)
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    rows = []
    for plan in setup.plans:
        if not view.joint.frames(plan.task):
            continue
        series = load_series(view.joint, plan.task)
        for family, alpha in FAMILIES.items():
            k = alpha_index(alphas, alpha)
            for t in np.flatnonzero(series.eligible):
                row = {"set": name, "task": plan.task, "frame": int(series.frames[t]), "family": family}
                for label, mean_key, std_key in DISTRIBUTIONS:
                    row[f"mean_{label}"] = _value(series, mean_key, t, k)
                    row[f"std_{label}"] = _value(series, std_key, t, k)
                rows.append(row)
    return pd.DataFrame(rows)


def summary_table(setup) -> pd.DataFrame:
    """Temporal summary columns of the primary and reference joint channel per set, task and channel family."""
    rows = []
    for name in SETS:
        directory = setup.output / name
        primary = _read(directory / "temporal" / "temporal_joint.csv")
        reference = _read(directory / "reference" / "temporal_joint_reference.csv")
        for plan in setup.plans:
            for family, alpha in FAMILIES.items():
                row: dict[str, Any] = {"set": name, "task": plan.task, "family": family}
                for prefix, table, channel in (("sf", primary, f"complete/alpha={alpha:g}"), ("ref", reference, f"alpha={alpha:g}")):
                    hit = table[(table["task"] == plan.task) & (table["channel"] == channel)] if len(table) else table
                    for column in SUMMARY_COLUMNS:
                        row[f"{prefix}_{column}"] = hit.iloc[0][column] if len(hit) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()



def reproducibility_table(setup) -> pd.DataFrame:
    """Agreement of the relative divergence between random split halves, per set, task and family."""
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    rows = []
    for name in SETS:
        view = setup.view(name)
        for plan in setup.plans:
            if not view.joint.frames(plan.task):
                continue
            series = load_series(view.joint, plan.task)
            for family, alpha in FAMILIES.items():
                k = alpha_index(alphas, alpha)
                for prefix, label in (("complete__", "sf"), ("ref__", "ref")):
                    rel = series.arrays.get(f"{prefix}rel_div")
                    half = series.arrays.get(f"{prefix}half_rel_div")
                    if rel is None:
                        continue
                    row: dict[str, Any] = {"set": name, "task": plan.task, "family": family, "statistic": label}
                    if half is not None:
                        pairs = half.shape[1] // 2
                        a, b = half[:, 0:2 * pairs:2, k], half[:, 1:2 * pairs:2, k]
                        row["split_half_corr"] = float(np.nanmean([correlation(a[:, i], b[:, i]) for i in range(pairs)])) if pairs else np.nan
                        both = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
                        row["split_half_sign_agreement"] = float((np.sign(a[both]) == np.sign(b[both])).mean()) if both.any() else np.nan
                    matched = series.arrays.get(f"{prefix}matched_rel_div_mean")
                    if matched is not None:
                        row["matched_corr"] = correlation(rel[:, k], matched[:, k])
                        row["matched_mean_diff"] = float(np.nanmean(matched[:, k] - rel[:, k]))
                        row["matched_std_mean"] = float(np.nanmean(series.arrays[f"{prefix}matched_rel_div_std"][:, k]))
                    scene = series.arrays.get(f"{prefix}scene_rel_div")
                    if scene is not None:
                        row["same_layout_corr"] = correlation(rel[:, k], scene[:, k])
                        row["same_layout_mean_rel_div"] = float(np.nanmean(scene[:, k]))
                        row["mean_rel_div"] = float(np.nanmean(rel[:, k]))
                        z = series.arrays.get(f"{prefix}scene_rel_div_z")
                        if z is not None and np.isfinite(z[:, k]).any():
                            row["same_layout_frac_abs_z_gt_2"] = float(np.nanmean(np.abs(z[np.isfinite(z[:, k]), k]) > 2))
                    rows.append(row)
    return pd.DataFrame(rows)


# ---- figures ---------------------------------------------------------------------------------


def _grid(plt, count: int, columns: int = 4, height: float = 2.3):
    rows = -(-count // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, height * rows), squeeze=False, sharex=False)
    for ax in axes.ravel()[count:]:
        ax.axis("off")
    return fig, axes.ravel()


def plot_attrition(setup, attrition: pd.DataFrame, path: Path, dpi: int) -> Path:
    """Active episodes of each group over time, one panel per task."""
    plt = pyplot()
    fig, axes = _grid(plt, len(setup.plans))
    for ax, plan in zip(axes, setup.plans, strict=False):
        part = attrition[attrition["task"] == plan.task]
        for g, color in zip(GROUPS, (HUMAN_COLOR, SUCCESS_COLOR, FAILURE_COLOR), strict=True):
            ax.plot(part["frame"], part[f"all_n_{g}"], color=color, label=g)
        ax.axhline(setup.options.min_per_class, color="k", ls="--", lw=0.6)
        ax.set_title(plan.task, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7)
    fig.suptitle("episodes still active per population (all episodes); dashed: minimum per outcome", fontsize=9)
    return save_figure(fig, path, dpi)


def plot_speed(setup, path: Path, dpi: int) -> Path:
    """Labeled lengths of each group, per task."""
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(1.1 * len(setup.plans) + 2, 4))
    positions, labels = [], []
    for i, plan in enumerate(setup.plans):
        for j, (g, color) in enumerate(zip(GROUPS, (HUMAN_COLOR, SUCCESS_COLOR, FAILURE_COLOR), strict=True)):
            lengths = [n for n, group in zip(plan.lengths, plan.groups, strict=True) if group == g]
            if lengths:
                box = ax.boxplot(lengths, positions=[i * 4 + j], widths=0.8, patch_artist=True, showfliers=False)
                box["boxes"][0].set_facecolor(color)
        positions.append(i * 4 + 1)
        labels.append(plan.task)
    ax.set_xticks(positions, labels, rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("labeled episode length (frames)")
    ax.set_title("episode length: H (blue), S (green), F (red)", fontsize=9)
    return save_figure(fig, path, dpi)


def plot_distributions(setup, table: pd.DataFrame, family: str, path: Path, dpi: int) -> Path | None:
    """The six distance distributions over time for one channel family."""
    part = table[table["family"] == family]
    if part.empty:
        return None
    plt = pyplot()
    fig, axes = _grid(plt, len(setup.plans))
    colors = {"SS": SUCCESS_COLOR, "FF": FAILURE_COLOR, "SF": "#762a83", "HS": "#5aae61", "HF": "#e08214", "HH": HUMAN_COLOR}
    styles = {"SS": "-", "FF": "-", "SF": "-", "HS": "--", "HF": "--", "HH": ":"}
    for ax, plan in zip(axes, setup.plans, strict=False):
        sub = part[part["task"] == plan.task]
        for label, _, _ in DISTRIBUTIONS:
            ax.plot(sub["frame"], sub[f"mean_{label}"], color=colors[label], ls=styles[label], lw=1.1, label=label)
        ax.set_title(plan.task, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=6, ncol=3)
    fig.suptitle(f"mean pairwise distance, {family} channel (normalised by the mean rollout-rollout distance)", fontsize=9)
    return save_figure(fig, path, dpi)


def plot_reference(setup, name: str, family: str, path: Path, dpi: int) -> Path | None:
    """Primary and human-referenced relative divergence over time."""
    view = setup.view(name)
    k = alpha_index([float(a) for a in setup.config["joint"]["alphas"]], FAMILIES[family])
    plt = pyplot()
    fig, axes = _grid(plt, len(setup.plans), height=2.6)
    drawn = False
    for ax, plan in zip(axes, setup.plans, strict=False):
        if not view.joint.frames(plan.task):
            continue
        s = load_series(view.joint, plan.task)
        for prefix, color, label in (("complete__", "#762a83", "failure vs success (SF)"), ("ref__", "#e08214", "distance to humans (HF vs HS)")):
            if f"{prefix}rel_div" not in s.arrays:
                continue
            ax.plot(s.frames, s.arrays[f"{prefix}rel_div"][:, k], color=color, lw=1.1, label=label)
            mean, std = s.arrays[f"{prefix}rel_div_null_mean"][:, k], s.arrays[f"{prefix}rel_div_null_std"][:, k]
            ax.fill_between(s.frames, mean - 2 * std, mean + 2 * std, color=color, alpha=0.18, lw=0)
            drawn = True
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(plan.task, fontsize=8)
        ax.tick_params(labelsize=7)
    if not drawn:
        pyplot().close(fig)
        return None
    axes[0].legend(fontsize=6)
    fig.suptitle(f"{name} set, {family}: relative divergence with permutation noise floor (mean ± 2 sd)", fontsize=9)
    return save_figure(fig, path, dpi)


def plot_auroc(setup, name: str, family: str, path: Path, dpi: int) -> Path | None:
    """Primary and human-referenced AUROC over time."""
    view = setup.view(name)
    k = alpha_index([float(a) for a in setup.config["joint"]["alphas"]], FAMILIES[family])
    plt = pyplot()
    fig, axes = _grid(plt, len(setup.plans), height=2.6)
    drawn = False
    for ax, plan in zip(axes, setup.plans, strict=False):
        if not view.joint.frames(plan.task):
            continue
        s = load_series(view.joint, plan.task)
        for prefix, color in (("complete__", "#762a83"), ("ref__", "#e08214")):
            if f"{prefix}auroc" in s.arrays:
                ax.plot(s.frames, s.arrays[f"{prefix}auroc"][:, k], color=color, lw=1.1)
                drawn = True
        ax.axhline(0.5, color="k", lw=0.5)
        ax.set_title(plan.task, fontsize=8)
        ax.tick_params(labelsize=7)
    if not drawn:
        plt.close(fig)
        return None
    fig.suptitle(f"{name} set, {family}: AUROC (purple: distance discriminant, orange: mean distance to humans)", fontsize=9)
    return save_figure(fig, path, dpi)


def plot_consolidated(setup, name: str, path: Path, dpi: int) -> Path | None:
    """Primary and human-referenced relative divergence of every task, visual and state, in one figure."""
    view = setup.view(name)
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    plt = pyplot()
    panels = [(f, p, key) for f in ("visual", "state") for p, key in (("complete__", "SF rel_div"), ("ref__", "HF vs HS rel_div"))]
    frames = sorted({int(f) for plan in setup.plans for f in view.joint.frames(plan.task)})
    if not frames:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.34 * len(setup.plans) + 3.5), squeeze=False)
    for ax, (family, prefix, title) in zip(axes.ravel(), panels, strict=True):
        k = alpha_index(alphas, FAMILIES[family])
        grid = np.full((len(setup.plans), len(frames)), np.nan)
        for i, plan in enumerate(setup.plans):
            if not view.joint.frames(plan.task):
                continue
            s = load_series(view.joint, plan.task)
            if f"{prefix}rel_div" not in s.arrays:
                continue
            for t, frame in enumerate(s.frames):
                grid[i, frames.index(int(frame))] = s.arrays[f"{prefix}rel_div"][t, k]
        limit = np.nanpercentile(np.abs(grid), 98) if np.isfinite(grid).any() else 1.0
        image = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest",
                          extent=(frames[0], frames[-1] + setup.stride, len(setup.plans), 0))
        ax.set_yticks(np.arange(len(setup.plans)) + 0.5, [p.task for p in setup.plans], fontsize=6)
        ax.set_title(f"{family}: {title}", fontsize=9)
        ax.set_xlabel("frame", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle(f"{name} set: relative divergence of all tasks (blank: timestep excluded)", fontsize=10)
    return save_figure(fig, path, dpi)


# ---- report ----------------------------------------------------------------------------------


def md_table(table: pd.DataFrame, floats: str = "{:.3f}") -> str:
    """A data frame as a Markdown table."""
    if table.empty:
        return "_no rows_"

    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else floats.format(v)
        return str(v)

    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "|".join("---" for _ in table.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def make_report(setup) -> None:
    """Write the report tables, figures and ``REPORT.md``."""
    out = setup.output / "report"
    tables, plots = out / "tables", out / "plots"
    dpi = int(setup.config["plots"]["dpi"])
    tables.mkdir(parents=True, exist_ok=True)
    attrition, speed = attrition_table(setup), speed_table(setup)
    summary, repro = summary_table(setup), reproducibility_table(setup)
    attrition.to_csv(tables / "population_by_frame.csv", index=False)
    speed.to_csv(tables / "episode_length_by_group.csv", index=False)
    summary.to_csv(tables / "consolidated_summary.csv", index=False, float_format="%.17g")
    repro.to_csv(tables / "reproducibility.csv", index=False, float_format="%.17g")
    distributions = {name: distribution_table(setup, name) for name in SETS}
    for name, table in distributions.items():
        table.to_csv(tables / f"distance_distributions_{name}.csv", index=False, float_format="%.17g")
    written = [plot_attrition(setup, attrition, plots / "population_attrition.png", dpi), plot_speed(setup, plots / "episode_length.png", dpi)]
    for name in SETS:
        for family in FAMILIES:
            for path in (plot_distributions(setup, distributions[name], family, plots / f"distances_{name}_{family}.png", dpi),
                         plot_reference(setup, name, family, plots / f"reference_divergence_{name}_{family}.png", dpi),
                         plot_auroc(setup, name, family, plots / f"auroc_{name}_{family}.png", dpi)):
                if path:
                    written.append(path)
        path = plot_consolidated(setup, name, plots / f"consolidated_{name}.png", dpi)
        if path:
            written.append(path)
    verify = out.parent / "verify.json"
    verified = json.loads(verify.read_text(encoding="utf-8")) if verify.is_file() else None
    (out / "REPORT.md").write_text(compose(setup, attrition, speed, summary, repro, verified, written, out), encoding="utf-8")
    print(f"Wrote {out / 'REPORT.md'}, {len(written)} figures and the tables under {tables}")


def compose(setup, attrition, speed, summary, repro, verified, written, out: Path) -> str:
    """Markdown text of the report."""
    counts = {g: sum(p.groups.count(g) for p in setup.plans) for g in GROUPS}
    train = {g: sum(len([i for i in p.members((g,), True)]) for p in setup.plans) for g in GROUPS}
    options = setup.options
    lines = [
        "# All-episode divergence: H, S and F populations",
        "",
        f"Tasks: {', '.join(p.task for p in setup.plans)}.",
        f"Episodes: H {counts['H']}, S {counts['S']}, F {counts['F']} (all splits); training pool (train split minus the fixed test split): "
        f"H {train['H']}, S {train['S']}, F {train['F']}.",
        f"Stride {setup.stride}; {options.bootstrap} bootstrap resamples, {options.permutations} permutations, "
        f"{int(options.ci_level * 100)}% intervals, minimum {options.min_per_class} per outcome, {setup.min_humans} active humans for the reference statistics.",
        "",
        "H are successful human demonstrations (a separate reference population), S successful and F failed autonomous rollouts. "
        "The primary result is S versus F inside the autonomous rollouts (SF vs within-outcome distance). The reference statistic is "
        "(mean HF - mean HS) / mean HS: how much farther failed than successful rollouts are from the humans at the same absolute frame. "
        "Sets: `all` uses every episode; `train` uses only the training pool and reproduces the six-task audit's statistics for its tasks.",
        "",
        "## Verification",
        "",
    ]
    if verified is None:
        lines.append("`verify.json` is missing; run the verify stage.")
    else:
        lines.append(f"Passed: {verified['passed']}; failed checks: {len(verified['failures'])}.")
        lines += [f"- {f}" for f in verified["failures"][:20]]
    lines += [
        "", "## Caveats that apply to every number", "",
        "- Absolute time only: humans finish faster than the rollouts, so a human at frame t is further along its task than a rollout at frame t. "
        "Episode-length distributions below; no time warping was applied.",
        "- Kitchen layouts differ between episodes. The same-layout columns in the reproducibility table restrict pairs to one layout; "
        "permutations for those stay inside layout blocks.",
        "- Episodes drop out as they end (attrition); timesteps with fewer than the minimum per outcome (or humans) are excluded and only counted. "
        "Statistics at late frames come from few, mostly failed, episodes.",
        "- Human-human distances (HH) are saved only at timesteps where the outcome statistics are eligible.",
        "", "## Episode lengths by group", "", md_table(speed, "{:.0f}"),
        "", "## Consolidated summary (sustained onset and peak per task)", "",
    ]
    for name in SETS:
        lines += [f"### {name} set", ""]
        for family in FAMILIES:
            part = summary[(summary["set"] == name) & (summary["family"] == family)]
            if part.empty:
                continue
            columns = ["task", "sf_n_eligible", "sf_first_sustained_frame", "sf_peak_rel_div", "sf_peak_z", "sf_mean_auroc",
                       "ref_n_eligible", "ref_first_sustained_frame", "ref_peak_rel_div", "ref_peak_z", "ref_mean_auroc"]
            lines += [f"**{family}** (sf: S vs F; ref: HF vs HS)", "", md_table(part[columns]), ""]
    lines += ["## Reproducibility, matched populations and same-layout agreement", "", md_table(repro.groupby(["set", "family", "statistic"]).mean(numeric_only=True).reset_index()), ""]
    lines += ["Per-task rows: `tables/reproducibility.csv`.", "", "## Files", ""]
    lines += [f"- `{p.relative_to(out)}`" for p in sorted(written)]
    lines += [
        "- `tables/population_by_frame.csv`, `tables/distance_distributions_{all,train}.csv` (all six distributions per timestep), "
        "`tables/consolidated_summary.csv`, `tables/episode_length_by_group.csv`",
        "- per set: `<set>/temporal/*.csv` (S vs F), `<set>/reference/*.csv` (human-referenced) and the saved per-timestep statistics",
        "- `matrices/`: per-timestep distance matrices over all active episodes (group codes: 0 H, 1 S, 2 F)",
    ]
    return "\n".join(lines) + "\n"
