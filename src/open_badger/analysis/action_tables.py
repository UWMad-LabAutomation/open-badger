"""Tables of the action divergence analysis, built from the saved per-timestep statistics only."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.temporal import Series, TemporalConfig, fwer_adjusted, run_start, temporal_summary
from open_badger.analysis.tokens import StatStore

SKIP = ("episodes", "success", "episode_lengths", "timestep", "eligible")


def load_families(store: StatStore, task: str, families: Sequence[str], marker: str = "rel_div") -> dict[str, Series]:
    """One :class:`Series` per family; a timestep is eligible for a family when the family was saved for it."""
    frames = store.frames(task)
    per_family: dict[str, dict[str, dict[int, np.ndarray]]] = {f: {} for f in families}
    present = {f: np.zeros(len(frames), dtype=bool) for f in families}
    counts: dict[str, tuple[list[int], list[int]]] = {f: ([0] * len(frames), [0] * len(frames)) for f in families}
    for index, frame in enumerate(frames):
        saved = store.load(task, frame)
        for family in families:
            if f"{family}__{marker}" not in saved:
                continue
            present[family][index] = True
            fwd = family in ("base_fwd", "fwd", "fwd_cells", "cumfwd") or family.startswith("joint_fwd")
            counts[family][0][index] = int(saved["fwd_n_success" if fwd else "n_success"]) if ("fwd_n_success" in saved or not fwd) else 0
            counts[family][1][index] = int(saved["fwd_n_failure" if fwd else "n_failure"]) if ("fwd_n_failure" in saved or not fwd) else 0
            for key, value in saved.items():
                if key.startswith(f"{family}__"):
                    per_family[family].setdefault(key[len(family) + 2 :], {})[index] = value
    out = {}
    for family in families:
        arrays = {}
        for key, rows in per_family[family].items():
            template = next(iter(rows.values()))
            stacked = np.full((len(frames), *template.shape), np.nan)
            for index, value in rows.items():
                if value.shape == template.shape:
                    stacked[index] = value
            arrays[key] = stacked
        out[family] = Series(task, np.array(frames), present[family], np.array(counts[family][0]), np.array(counts[family][1]), arrays)
    return out


def count_runs(flags: np.ndarray, length: int) -> int:
    runs, start = 0, 0
    while True:
        found = run_start(flags, length, start)
        if found is None:
            return runs
        end = found + length
        while end < len(flags) and flags[end]:
            end += 1
        runs += 1
        start = end


def channel_rows(series: Series, names: Sequence[str], config: TemporalConfig, population: str, family: str) -> pd.DataFrame:
    """Onset, persistence and recovery of every channel; adjusted over the family's channels and timesteps."""
    if not series.eligible.any() or "rel_div_z" not in series.arrays:
        return pd.DataFrame()
    rel, z, auroc = series.arrays["rel_div"], series.arrays["rel_div_z"], series.arrays["auroc"]
    _, p_task = fwer_adjusted(z, series.arrays["rel_div_max_abs_z_perm"], series.eligible)
    rows = []
    for k, name in enumerate(names):
        row = {"task": series.task, "population": population, "family": family, "channel": name}
        row.update(temporal_summary(series.frames, rel[:, k], z[:, k], p_task[:, k], auroc[:, k], config))
        significant = np.isfinite(p_task[:, k]) & (p_task[:, k] < config.alpha)
        row["n_runs"] = count_runs(significant[np.isfinite(rel[:, k])], config.sustained_steps)
        row["mean_rel_div"] = float(np.nanmean(rel[:, k])) if np.isfinite(rel[:, k]).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def long_table(series: Series, names: Sequence[str], family: str, population: str) -> pd.DataFrame:
    """Every per-channel statistic at every eligible timestep, unrounded."""
    stats = {k: v for k, v in series.arrays.items() if v.ndim == 2 and v.shape[1] == len(names) and not k.endswith("max_abs_z_perm")}
    if not stats:
        return pd.DataFrame()
    index = np.flatnonzero(series.eligible)
    frame = {
        "task": series.task, "population": population, "family": family,
        "frame": np.repeat(series.frames[index], len(names)), "channel": np.tile(list(names), len(index)),
        "n_success": np.repeat(series.n_success[index], len(names)), "n_failure": np.repeat(series.n_failure[index], len(names)),
    }
    for key, values in stats.items():
        frame[key] = values[index].reshape(-1)
    return pd.DataFrame(frame)


# ---- headline channels ----------------------------------------------------------------------------


def headline_onsets(
    store: StatStore, task: str, population: str, names: Sequence[str], family_names: Mapping[str, list[str]], config: TemporalConfig,
    useful_auroc: float, fps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Onsets of the headline channels adjusted jointly over those channels and all timesteps (and a series table)."""
    frames = store.frames(task)
    prefix = f"headline_{population}"
    members = [(n.split("/")[0], n.split("/", 1)[1]) for n in names]
    families = sorted({f for f, _ in members})
    series = load_families(store, task, families)
    T, K = len(frames), len(names)
    rel, auroc = np.full((T, K), np.nan), np.full((T, K), np.nan)
    null_rel: dict[int, np.ndarray] = {}
    null_auroc: dict[int, np.ndarray] = {}
    for t, frame in enumerate(frames):
        saved = store.load(task, frame)
        if f"{prefix}__rel_div_null" not in saved:
            continue
        null_rel[t], null_auroc[t] = saved[f"{prefix}__rel_div_null"], saved[f"{prefix}__auroc_null"]
    for k, (family, channel) in enumerate(members):
        s = series[family]
        if "rel_div" in s.arrays and channel in family_names[family]:
            i = family_names[family].index(channel)
            rel[:, k], auroc[:, k] = s.arrays["rel_div"][:, i], s.arrays["auroc"][:, i]
    usable = np.array([t in null_rel for t in range(T)]) & np.isfinite(rel).any(1)
    permutations = next(iter(null_rel.values())).shape[0] if null_rel else 0
    out_rows, long_rows = [], []
    adjusted = {}
    for stat, observed, nulls in (("rel_div", rel, null_rel), ("auroc", auroc, null_auroc)):
        z = np.full((T, K), np.nan)
        peak = np.full((permutations, K), -np.inf) if permutations else None
        zperm_max = np.full(permutations, -np.inf)
        for t in np.flatnonzero(usable):
            null = nulls[t]
            mean, std = np.nanmean(null, 0), np.nanstd(null, 0, ddof=1)
            ok = np.isfinite(observed[t]) & np.isfinite(std) & (std > 0)
            z[t, ok] = (observed[t, ok] - mean[ok]) / std[ok]
            zp = np.abs((null - mean) / np.where(std > 0, std, np.nan))
            zperm_max = np.maximum(zperm_max, np.nanmax(np.where(np.isfinite(zp), zp, -np.inf), axis=1))
        p = np.full((T, K), np.nan)
        finite = np.isfinite(zperm_max) & (zperm_max > -np.inf)
        for t in np.flatnonzero(usable):
            ok = np.isfinite(z[t])
            p[t, ok] = (1.0 + (zperm_max[None, finite] >= np.abs(z[t, ok])[:, None]).sum(1)) / (1.0 + finite.sum())
        adjusted[stat] = (z, p)
    sustained = config.sustained_steps
    for k, name in enumerate(names):
        ok = usable & np.isfinite(rel[:, k])
        z_rel, p_rel = adjusted["rel_div"][0][:, k], adjusted["rel_div"][1][:, k]
        z_auc, p_auc = adjusted["auroc"][0][:, k], adjusted["auroc"][1][:, k]
        row = {"task": task, "population": population, "channel": name, "n_eligible": int(ok.sum())}
        row.update({f"rel_div_{k2}": v for k2, v in temporal_summary(np.array(frames), rel[:, k], z_rel, p_rel, auroc[:, k], config).items()})
        divergent = ok & np.isfinite(p_rel) & (p_rel < config.alpha)
        discriminating = ok & np.isfinite(p_auc) & (p_auc < config.alpha) & (np.nan_to_num(auroc[:, k], nan=0.0) >= useful_auroc)
        for label, flags in (("divergence", divergent), ("discrimination", discriminating)):
            idx = np.flatnonzero(ok)
            start = run_start(flags[idx], sustained)
            first = np.argmax(flags[idx]) if flags[idx].any() else None
            row[f"{label}_first_frame"] = float(np.array(frames)[idx][first]) if first is not None else np.nan
            row[f"{label}_first_sustained_frame"] = float(np.array(frames)[idx][start]) if start is not None else np.nan
            row[f"{label}_first_sustained_seconds"] = row[f"{label}_first_sustained_frame"] / fps
            row[f"{label}_runs"] = count_runs(flags[idx], sustained)
        out_rows.append(row)
        for t in np.flatnonzero(ok):
            long_rows.append({"task": task, "population": population, "channel": name, "frame": frames[t], "rel_div": rel[t, k],
                              "rel_div_z": z_rel[t], "rel_div_p_adjusted": p_rel[t], "auroc": auroc[t, k], "auroc_z": z_auc[t],
                              "auroc_p_adjusted": p_auc[t]})
    return pd.DataFrame(out_rows), pd.DataFrame(long_rows)


# ---- populations ----------------------------------------------------------------------------------


def population_table(store: StatStore, task: str) -> pd.DataFrame:
    rows = []
    for frame in store.frames(task):
        saved = store.load(task, frame)
        rows.append({
            "task": task, "frame": frame, "active": int(len(saved["episodes"])), "n_success": int(saved["n_success"]),
            "n_failure": int(saved["n_failure"]), "eligible": bool(saved["eligible"]),
            "forward_valid": int(saved["fwd_n_valid"]) if "fwd_n_valid" in saved else np.nan,
            "forward_excluded": int(saved["fwd_n_excluded"]) if "fwd_n_excluded" in saved else np.nan,
            "forward_n_success": int(saved["fwd_n_success"]) if "fwd_n_success" in saved else np.nan,
            "forward_n_failure": int(saved["fwd_n_failure"]) if "fwd_n_failure" in saved else np.nan,
            "forward_eligible": bool(saved["fwd_eligible"]) if "fwd_eligible" in saved else False,
        })
    return pd.DataFrame(rows)


# ---- reproducibility ------------------------------------------------------------------------------


def reproducibility_rows(series: Series, names: Sequence[str], family: str, population: str) -> pd.DataFrame:
    """Agreement of outcome-stratified split halves and matched subsamples with the full-population curves."""
    if "half_rel_div" not in series.arrays or not series.eligible.any():
        return pd.DataFrame()
    half, rel, auroc = series.arrays["half_rel_div"], series.arrays["rel_div"], series.arrays["auroc"]
    half_auroc = series.arrays["half_auroc"]
    rows = []
    for k, name in enumerate(names):
        a, b = half[:, 0::2, k], half[:, 1::2, k]
        corr, sign = [], []
        for r in range(a.shape[1]):
            ok = np.isfinite(a[:, r]) & np.isfinite(b[:, r])
            if ok.sum() >= 4:
                corr.append(float(np.corrcoef(a[ok, r], b[ok, r])[0, 1]))
                sign.append(float(np.mean(np.sign(a[ok, r]) == np.sign(b[ok, r]))))
        ok = np.isfinite(rel[:, k]) & np.isfinite(series.arrays["matched_rel_div_mean"][:, k])
        rows.append({
            "task": series.task, "population": population, "family": family, "channel": name,
            "split_half_rel_div_correlation": float(np.mean(corr)) if corr else np.nan,
            "split_half_sign_agreement": float(np.mean(sign)) if sign else np.nan,
            "split_half_mean_auroc_A": float(np.nanmean(half_auroc[:, 0::2, k])), "split_half_mean_auroc_B": float(np.nanmean(half_auroc[:, 1::2, k])),
            "matched_rel_div_correlation": float(np.corrcoef(rel[ok, k], series.arrays["matched_rel_div_mean"][ok, k])[0, 1]) if ok.sum() >= 4 else np.nan,
            "mean_auroc": float(np.nanmean(auroc[:, k])), "mean_matched_auroc": float(np.nanmean(series.arrays["matched_auroc_mean"][:, k])),
        })
    return pd.DataFrame(rows)


def write_csv(table: pd.DataFrame, path: Path) -> None:
    if len(table):
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.17g")


def read_names(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---- everything ---------------------------------------------------------------------------------

FORWARD = ("base_fwd", "fwd", "fwd_cells", "cumfwd")
PREVIOUS_STATE_MOTION = tuple(f"d{d}/vector" for d in (4, 16, 32, 64))


def joint_family_names(specs: Sequence[str]) -> list[str]:
    return [f"joint_{spec.replace('.', '_')}" for spec in specs]


def selection_rows(series: Series, weights: np.ndarray, names: Sequence[str], family: str, min_frame: int) -> pd.DataFrame:
    """Choose the best weights on one half of the episodes and score them on the other (all splits, both directions)."""
    half = series.arrays.get("half_auroc")
    if half is None:
        return pd.DataFrame()
    usable = series.eligible & (series.frames >= min_frame)
    pair_only = np.flatnonzero(weights[:, 2] == 0)
    rows = []
    for r in range(half.shape[1] // 2):
        for direction, (sel, held) in {"A_to_B": (2 * r, 2 * r + 1), "B_to_A": (2 * r + 1, 2 * r)}.items():
            chosen_score = np.nanmean(half[usable][:, sel, :], axis=0)
            held_score = np.nanmean(half[usable][:, held, :], axis=0)
            best = int(np.nanargmax(chosen_score))
            best_pair = int(pair_only[np.nanargmax(chosen_score[pair_only])])
            rows.append({
                "task": series.task, "family": family, "split": r, "direction": direction,
                "chosen": names[best], "held_out_auroc": held_score[best], "selection_auroc": chosen_score[best],
                "chosen_visual_state": names[best_pair], "held_out_auroc_visual_state": held_score[best_pair],
                "held_out_increment": held_score[best] - held_score[best_pair],
            })
    return pd.DataFrame(rows)


def joint_summary_rows(series: Series, names: Sequence[str], family: str, min_frame: int) -> pd.DataFrame:
    usable = series.eligible & (series.frames >= min_frame)
    if not usable.any():
        return pd.DataFrame()
    a = series.arrays
    rows = []
    for k, name in enumerate(names):
        row = {"task": series.task, "family": family, "weights": name, "frames": int(usable.sum()),
               "mean_auroc": np.nanmean(a["auroc"][usable, k]), "mean_rel_div": np.nanmean(a["rel_div"][usable, k]),
               "mean_matched_auroc": np.nanmean(a["matched_auroc_mean"][usable, k])}
        for stat in ("auroc", "rel_div"):
            delta = a[f"delta_{stat}"][usable, k]
            row[f"mean_delta_{stat}"] = np.nanmean(delta)
            lo, hi = a[f"delta_{stat}_ci_lo"][usable, k], a[f"delta_{stat}_ci_hi"][usable, k]
            row[f"share_frames_delta_{stat}_ci_above_zero"] = float(np.nanmean(lo > 0))
            row[f"share_frames_delta_{stat}_ci_below_zero"] = float(np.nanmean(hi < 0))
            row[f"share_frames_delta_{stat}_p_perm_below_005"] = float(np.nanmean(a[f"delta_{stat}_p_perm"][usable, k] < 0.05))
        rows.append(row)
    return pd.DataFrame(rows)


def conditional_series(series: Series, count: int, label: str) -> Series:
    arrays = dict(series.arrays)
    if label == "cond":
        arrays["rel_div"], arrays["rel_div_z"] = arrays["relative_gap"], arrays["relative_gap_z"]
        arrays["rel_div_max_abs_z_perm"] = arrays["max_abs_z_perm"]
        arrays["auroc"] = np.full_like(arrays["rel_div"], np.nan)
    return Series(series.task, series.frames, series.eligible, series.n_success, series.n_failure, arrays)


def make_tables(setup) -> None:
    out = setup.output / "tables"
    cfg: TemporalConfig = setup.temporal
    useful, fps = float(setup.config["temporal"]["useful_auroc"]), float(setup.config["temporal"]["fps"])
    names = {**setup.names, "base": ["visual", "state", "vs"], "base_fwd": ["visual", "state", "vs"]}
    headline = read_names(setup.output / "actions" / "channels.json")["headline"]
    onsets, headlines, headline_series, populations, repro = [], [], [], [], []
    joint_cfg = setup.config["joint"]
    weight_info = read_names(setup.output / "joint" / "channels.json") if (setup.output / "joint" / "channels.json").is_file() else None
    joint_names = joint_family_names(joint_cfg["actions"])
    joint_onsets, joint_summary, joint_selection = [], [], []
    cond_info = read_names(setup.output / "conditional" / "channels.json") if (setup.output / "conditional" / "channels.json").is_file() else None
    cond_rows, local_rows = [], []
    cohort_rows = []
    for plan in setup.plans:
        task = plan.task
        series = load_families(setup.act, task, list(names))
        for family, s in series.items():
            population = "forward" if family in FORWARD else "active"
            onsets.append(channel_rows(s, names[family], cfg, population, family))
            repro.append(reproducibility_rows(s, names[family], family, population))
            write_csv(long_table(s, names[family], family, population), out / "series" / f"{family}_{task}.csv")
        for population in ("active", "forward"):
            table, long = headline_onsets(setup.act, task, population, headline[population], names, cfg, useful, fps)
            headlines.append(table)
            headline_series.append(long)
        populations.append(population_table(setup.act, task))
        if weight_info is not None and setup.joint_store.frames(task):
            weights = np.array(weight_info["weights"])
            joint = load_families(setup.joint_store, task, joint_names)
            for family, s in joint.items():
                if not s.eligible.any():
                    continue
                onsets.append(channel_rows(s, weight_info["names"], cfg, "forward" if "_fwd_" in family else "active", family))
                write_csv(long_table(s, weight_info["names"], family, "forward" if "_fwd_" in family else "active"), out / "joint" / f"{family}_{task}.csv")
                joint_summary.append(joint_summary_rows(s, weight_info["names"], family, cfg.min_frame))
                joint_selection.append(selection_rows(s, weights, weight_info["names"], family, cfg.min_frame))
        if cond_info is not None and setup.cond_store.frames(task):
            combos = [f"{c['scope']}|{c['base']}|{c['action']}|k{c['k']}" for c in cond_info["combos"]]
            local = [f"{c['base']}|{c['action']}|k{c['k']}|m{c['take']}" for c in cond_info["local"]]
            cond = load_families(setup.cond_store, task, ["cond"], "gap")["cond"]
            if cond.eligible.any():
                write_csv(long_table(cond, combos, "cond", "mixed"), out / "conditional" / f"cond_{task}.csv")
                cond_rows.append(channel_rows(conditional_series(cond, len(combos), "cond"), combos, cfg, "mixed", "cond"))
            loc = load_families(setup.cond_store, task, ["local"], "delta_auroc")["local"]
            if loc.eligible.any():
                write_csv(long_table(loc, local, "local", "mixed"), out / "conditional" / f"local_{task}.csv")
        ends = read_names(setup.output / "cohort" / "channels.json") if (setup.output / "cohort" / "channels.json").is_file() else None
        if ends is not None and setup.cohort_store.frames(task):
            for end in ends["end_frames"]:
                for label, cohort_names in ends["channels"].items():
                    s = load_families(setup.cohort_store, task, [f"end{end}_{label}"])[f"end{end}_{label}"]
                    if s.eligible.any():
                        write_csv(long_table(s, cohort_names, f"end{end}_{label}", "cohort"), out / "cohort" / f"end{end}_{label}_{task}.csv")
                        for k, name in enumerate(cohort_names):
                            ok = s.eligible & np.isfinite(s.arrays["auroc"][:, k])
                            if ok.any():
                                cohort_rows.append({"task": task, "end_frame": end, "population": label, "channel": name, "frames": int(ok.sum()),
                                                    "mean_auroc": float(np.nanmean(s.arrays["auroc"][ok, k])), "mean_rel_div": float(np.nanmean(s.arrays["rel_div"][ok, k])),
                                                    "mean_matched_auroc": float(np.nanmean(s.arrays["matched_auroc_mean"][ok, k]))})
        print(f"[{task}] tables written", flush=True)
    for name, parts in (("family_onsets", onsets), ("headline_onsets", headlines), ("headline_series", headline_series),
                        ("populations", populations), ("reproducibility", repro), ("joint_summary", joint_summary),
                        ("joint_selection", joint_selection), ("conditional_onsets", cond_rows)):
        parts = [p for p in parts if len(p)]
        if parts:
            write_csv(pd.concat(parts, ignore_index=True), out / f"{name}.csv")
    if cohort_rows:
        write_csv(pd.DataFrame(cohort_rows), out / "cohort_summary.csv")
    write_csv(onset_summary(setup, out), out / "onset_summary.csv")


def onset_summary(setup, out: Path) -> pd.DataFrame:
    """Earliest sustained divergence and discrimination per task and modality, with differences to vision and state."""
    fps = float(setup.config["temporal"]["fps"])
    path = out / "headline_onsets.csv"
    rows = []
    previous = Path(setup.resolve(setup.config["reuse_root"])) / "temporal"
    prev_joint = pd.read_csv(previous / "temporal_joint.csv") if (previous / "temporal_joint.csv").is_file() else pd.DataFrame()
    prev_state = pd.read_csv(previous / "temporal_state.csv") if (previous / "temporal_state.csv").is_file() else pd.DataFrame()
    headline = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    for plan in setup.plans:
        task = plan.task
        entries: dict[str, tuple[float, float, str]] = {}
        if len(prev_joint):
            v = prev_joint[(prev_joint.task == task) & (prev_joint.channel == "complete/alpha=1")]
            entries["previous_visual"] = (float(v.first_sustained_frame.iloc[0]) if len(v) else np.nan, np.nan, "previous audit, family of 5 joint channels")
        if len(prev_state):
            s = prev_state[(prev_state.task == task) & (prev_state.channel == "vector_proper")]
            entries["previous_state"] = (float(s.first_sustained_frame.iloc[0]) if len(s) else np.nan, np.nan, "previous audit, family of 47 state channels")
            m = prev_state[(prev_state.task == task) & prev_state.channel.isin(PREVIOUS_STATE_MOTION)]
            entries["previous_state_motion"] = (float(m.first_sustained_frame.min()) if len(m) else np.nan, np.nan, "previous audit, earliest of the d4/d16/d32/d64 vectors")
        if len(headline):
            for _, r in headline[headline.task == task].iterrows():
                entries[r.channel] = (r.divergence_first_sustained_frame, r.discrimination_first_sustained_frame, f"{r.population} headline family")
        reference = {k: entries[k][0] for k in ("previous_visual", "previous_state", "base/visual", "base/state") if k in entries}
        for modality, (divergence, discrimination, source) in entries.items():
            row = {"task": task, "modality": modality, "source": source, "divergence_onset_frame": divergence,
                   "divergence_onset_seconds": divergence / fps if np.isfinite(divergence) else np.nan, "discrimination_onset_frame": discrimination}
            for ref, label in (("base/visual", "visual"), ("base/state", "state")):
                if ref in reference and np.isfinite(divergence) and np.isfinite(reference[ref]):
                    row[f"minus_{label}_frames"] = divergence - reference[ref]
                    row[f"minus_{label}_seconds"] = (divergence - reference[ref]) / fps
            rows.append(row)
    return pd.DataFrame(rows)
