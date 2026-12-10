"""Temporal evolution of outcome divergence, family-wise error control and token selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.divergence.tokens import StatStore

STAT_FAMILIES = ("rel_div", "auroc", "knn_auroc")


@dataclass(frozen=True)
class TemporalConfig:
    """Family-wise error rate, sustained-run length, smoothing and selection settings of the temporal tables."""
    alpha: float = 0.05
    sustained_steps: int = 3
    min_frame: int = 16
    selection_top: int = 64
    selection_split: int = 0
    selection_null_sets: int = 2000
    smooth_window: int = 3

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> TemporalConfig:
        """Settings from the ``temporal``, ``selection`` and ``plots`` blocks."""
        t = config.get("temporal", {}) or {}
        s = config.get("selection", {}) or {}
        return cls(
            alpha=float(t.get("alpha", cls.alpha)),
            sustained_steps=int(t.get("sustained_steps", cls.sustained_steps)),
            min_frame=int(t.get("min_frame", cls.min_frame)),
            selection_top=int(s.get("top_tokens", cls.selection_top)),
            selection_split=int(s.get("split", cls.selection_split)),
            selection_null_sets=int(s.get("null_sets", cls.selection_null_sets)),
            smooth_window=int((config.get("plots", {}) or {}).get("smooth_window", cls.smooth_window)),
        )


@dataclass
class Series:
    """Statistics of one task over its timesteps: ``arrays[name]`` is ``[T, ...]`` (NaN where ineligible)."""

    task: str
    frames: np.ndarray
    eligible: np.ndarray
    n_success: np.ndarray
    n_failure: np.ndarray
    arrays: dict[str, np.ndarray]


def load_series(store: StatStore, task: str, names: Sequence[str] | None = None) -> Series:
    """Collect saved per-timestep statistics; ``names=None`` loads every array present at eligible steps."""
    frames, eligible, n_s, n_f = [], [], [], []
    columns: dict[str, dict[int, np.ndarray]] = {}
    for index, frame in enumerate(store.frames(task)):
        saved = store.load(task, frame)
        frames.append(frame)
        eligible.append(bool(saved["eligible"]))
        n_s.append(int(saved["n_success"]))
        n_f.append(int(saved["n_failure"]))
        if not saved["eligible"]:
            continue
        for key, value in saved.items():
            if key in ("eligible", "n_success", "n_failure", "episodes", "success", "episode_lengths", "timestep", "alphas", "human_episodes", "n_human", "ref__eligible") \
                    or key.startswith(("D_", "info_")) or key.endswith("__episodes"):
                continue
            if names is None or key in names:
                columns.setdefault(key, {})[index] = value
    arrays = {}
    for key, rows in columns.items():
        template = next(iter(rows.values()))
        stacked = np.full((len(frames), *template.shape), np.nan)
        for index, value in rows.items():
            if value.shape == template.shape:
                stacked[index] = value
        arrays[key] = stacked
    return Series(task, np.array(frames), np.array(eligible), np.array(n_s), np.array(n_f), arrays)


def fwer_adjusted(observed_z: np.ndarray, null_max: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max-T adjusted p-values of ``|z|`` ``[T, K]`` against per-timestep permutation maxima ``[T, P]``.

    Returns ``(per_timestep, task_wide)``: the first controls the error over the channels of one
    timestep, the second over every channel and every eligible timestep of the task (the same label
    permutation is used at every timestep, so the maxima over time are joint, not independent).
    """
    abs_z = np.abs(observed_z)
    p_step = np.full(abs_z.shape, np.nan)
    p_task = np.full(abs_z.shape, np.nan)
    usable = eligible & np.isfinite(null_max).any(axis=1)
    if not usable.any():
        return p_step, p_task
    global_max = np.nanmax(null_max[usable], axis=0)
    for t in np.flatnonzero(usable):
        permutations = np.isfinite(null_max[t]).sum()
        p_step[t] = (1.0 + (null_max[t][None, :] >= abs_z[t][:, None]).sum(1)) / (1.0 + permutations)
        p_task[t] = (1.0 + (global_max[None, :] >= abs_z[t][:, None]).sum(1)) / (1.0 + len(global_max))
    return p_step, p_task


def run_start(flags: np.ndarray, length: int, start: int = 0) -> int | None:
    """Index of the first run of at least ``length`` consecutive True values at or after ``start``."""
    run = 0
    for i in range(start, len(flags)):
        run = run + 1 if flags[i] else 0
        if run >= length:
            return i - length + 1
    return None


def temporal_summary(
    frames: np.ndarray,
    rel_div: np.ndarray,
    z: np.ndarray,
    p_adjusted: np.ndarray,
    auroc: np.ndarray,
    config: TemporalConfig,
) -> dict[str, Any]:
    """Onset, persistence and recovery of one channel from its eligible timesteps only.

    ``significant`` means the task-wide adjusted p-value is below ``alpha``; a sustained divergence
    needs ``sustained_steps`` consecutive eligible timesteps with the same sign.
    """
    ok = np.isfinite(p_adjusted) & np.isfinite(rel_div)
    idx = np.flatnonzero(ok)
    out: dict[str, Any] = {"n_eligible": len(idx), "n_significant": 0, "fraction_significant": np.nan,
                           "first_reliable_frame": np.nan, "first_sustained_frame": np.nan, "peak_frame": np.nan,
                           "peak_rel_div": np.nan, "peak_z": np.nan, "peak_auroc": np.nan, "final_rel_div": np.nan,
                           "retention": np.nan, "recovered": False, "recovery_frame": np.nan, "mean_auroc": np.nan}
    if len(idx) == 0:
        return out
    f, r, zz, p, a = frames[idx], rel_div[idx], z[idx], p_adjusted[idx], auroc[idx]
    significant = p < config.alpha
    out["n_significant"] = int(significant.sum())
    out["fraction_significant"] = float(significant.mean())
    out["mean_auroc"] = float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
    if significant.any():
        out["first_reliable_frame"] = int(f[np.argmax(significant)])
    starts = [
        run for run in (run_start(significant & (np.sign(r) == sign), config.sustained_steps) for sign in (1.0, -1.0))
        if run is not None
    ]
    if starts:
        out["first_sustained_frame"] = int(f[min(starts)])
    peak = int(np.nanargmax(np.abs(zz))) if np.isfinite(zz).any() else 0
    out.update(peak_frame=int(f[peak]), peak_rel_div=float(r[peak]), peak_z=float(zz[peak]), peak_auroc=float(a[peak]),
               final_rel_div=float(r[-1]))
    if r[peak] != 0:
        out["retention"] = float(r[-1] / r[peak])
    if significant[peak]:
        later = run_start(~significant, config.sustained_steps, start=peak + 1)
        if later is not None:
            out["recovered"] = True
            out["recovery_frame"] = int(f[later])
    return out


# ---- token selection --------------------------------------------------------------------------


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def select_informative(
    half_auroc: np.ndarray, frames: np.ndarray, eligible: np.ndarray, split: int, config: TemporalConfig, seed: int
) -> dict[str, Any]:
    """Pick tokens on half A of ``split`` and test them on the disjoint half B (and the reverse).

    ``half_auroc`` is ``[T, 2R, K]``. A token's score is its mean AUROC excess over 0.5 across
    eligible timesteps; its sign (failure-like vs success-like) is fixed by the selecting half. The
    held-out score is compared with that of equally many random tokens given the same treatment.
    """
    usable = eligible & (frames >= config.min_frame)
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {"split": split, "top_tokens": config.selection_top}
    scores = {}
    for name, (sel, held) in {"A_to_B": (2 * split, 2 * split + 1), "B_to_A": (2 * split + 1, 2 * split)}.items():
        a = np.nanmean(half_auroc[usable, sel, :] - 0.5, axis=0)
        b = np.nanmean(half_auroc[usable, held, :] - 0.5, axis=0)
        sign = np.where(a >= 0, 1.0, -1.0)
        k = min(config.selection_top, int(np.isfinite(a).sum()))
        chosen = np.argsort(-np.abs(np.nan_to_num(a, nan=0.0)))[:k]
        selected_held = float(np.mean(sign[chosen] * b[chosen]))
        pool = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
        random_scores = np.array(
            [np.mean(sign[s] * b[s]) for s in (rng.choice(pool, size=k, replace=False) for _ in range(config.selection_null_sets))]
        ) if len(pool) >= k > 0 else np.array([np.nan])
        result[name] = {
            "selection_score": float(np.mean(np.abs(a[chosen]))) if k else float("nan"),
            "held_out_score": selected_held,
            "random_tokens_held_out_mean": float(np.nanmean(random_scores)),
            "random_tokens_held_out_p95": float(np.nanpercentile(random_scores, 95)),
            "held_out_percentile_among_random": float((random_scores < selected_held).mean()),
            "rank_correlation_all_tokens": _spearman(a, b),
            "sign_agreement_selected": float(np.mean(np.sign(a[chosen]) == np.sign(b[chosen]))) if k else float("nan"),
        }
        scores[name] = (a, chosen)
    a, chosen = scores["A_to_B"]
    weights = np.zeros_like(a)
    sign = np.where(a >= 0, 1.0, -1.0)
    weights[chosen] = np.abs(a[chosen])
    result["weights"] = weights / weights.sum() if weights.sum() > 0 else weights
    result["tokens"] = chosen.tolist()
    result["direction"] = sign[chosen].tolist()
    return result


def pair_scale(d: np.ndarray) -> float:
    """Mean over distinct pairs of a distance matrix (the label-free magnitude used to combine modalities)."""
    n = d.shape[0]
    return float(d[~np.eye(n, dtype=bool)].mean())


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centered NaN-aware moving average (supplementary smoothing only; never replaces the raw curve)."""
    if window <= 1:
        return values
    out = np.full_like(values, np.nan, dtype=float)
    half = window // 2
    for i in range(len(values)):
        chunk = values[max(0, i - half) : i + half + 1]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out
