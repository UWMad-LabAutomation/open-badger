"""Outcome-separability metrics computed from saved pairwise distance matrices.

Terminology: a *query* is one episode's observation at one timestep; its *neighbors* are the other
episodes' observations at the same absolute frame of the same task. The query never counts as its own
neighbor, so every class-conditioned quantity is leave-one-episode-out. Metrics that need more
neighbors of a class than exist are NaN (never substituted). Outcomes are 1 = success, 0 = failure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from open_badger.evaluation.metrics import auroc


@dataclass(frozen=True)
class MetricConfig:
    """Neighbor counts, suitability thresholds and divergence detector settings of the distance metrics."""
    neighbor_counts: tuple[int, ...] = (5, 10, 20, 50)
    conditioned_counts: tuple[int, ...] = (5, 10, 20)
    headline_k: int = 10
    separation_k: int = 5
    min_per_class: int = 5
    epsilon: float = 1e-8
    percentiles: tuple[float, ...] = (5, 25, 75, 95)
    divergence_threshold: float = 0.05
    nn_failure_threshold: float = 0.7
    sustained_steps: int = 3
    initial_steps: int = 3

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> MetricConfig:
        """Settings from the ``metrics`` and ``divergence`` blocks of the analysis config."""
        metrics = config.get("metrics", {}) or {}
        divergence = config.get("divergence", {}) or {}
        built = cls(
            neighbor_counts=tuple(int(k) for k in metrics.get("neighbor_counts", cls.neighbor_counts)),
            conditioned_counts=tuple(int(k) for k in metrics.get("conditioned_counts", cls.conditioned_counts)),
            headline_k=int(metrics.get("headline_k", cls.headline_k)),
            separation_k=int(metrics.get("separation_k", cls.separation_k)),
            min_per_class=int(metrics.get("min_per_class", cls.min_per_class)),
            epsilon=float(metrics.get("epsilon", cls.epsilon)),
            percentiles=tuple(float(p) for p in metrics.get("percentiles", cls.percentiles)),
            divergence_threshold=float(divergence.get("threshold", cls.divergence_threshold)),
            nn_failure_threshold=float(divergence.get("nn_failure_threshold", cls.nn_failure_threshold)),
            sustained_steps=int(divergence.get("sustained_steps", cls.sustained_steps)),
            initial_steps=int(divergence.get("initial_steps", cls.initial_steps)),
        )
        if built.headline_k not in built.neighbor_counts:
            raise ValueError("metrics.headline_k must be one of metrics.neighbor_counts.")
        if built.separation_k not in built.conditioned_counts:
            raise ValueError("metrics.separation_k must be one of metrics.conditioned_counts.")
        return built

    @property
    def all_k(self) -> tuple[int, ...]:
        """Every neighbor count used, including 1."""
        return tuple(sorted({1, *self.neighbor_counts}))

    @property
    def separation_ks(self) -> tuple[int, ...]:
        """Neighbor counts of the signed separation, including 1."""
        return tuple(sorted({1, *self.conditioned_counts}))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Entropy in bits of a Bernoulli(p); 0 at p in {0, 1}."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p)
    inside = (p > 0) & (p < 1)
    out[inside] = -(p[inside] * np.log2(p[inside]) + (1 - p[inside]) * np.log2(1 - p[inside]))
    return np.where(np.isnan(p), np.nan, out)


def _nearest_of_class(distances: np.ndarray, member: np.ndarray, k: int) -> np.ndarray:
    """Mean distance to each row's ``k`` nearest columns in ``member``; NaN where fewer than ``k`` exist."""
    masked = np.where(member[None, :], distances, np.inf)
    nearest = np.sort(masked, axis=1)[:, :k]
    count = np.isfinite(masked).sum(axis=1)
    if nearest.shape[1] < k:
        return np.full(len(distances), np.nan)
    return np.where(count >= k, nearest.mean(axis=1), np.nan)


def observation_metrics(
    distances: np.ndarray, success: np.ndarray, config: MetricConfig
) -> dict[str, np.ndarray]:
    """Per-query metrics for one task and timestep. ``distances`` has a NaN diagonal."""
    n = len(success)
    success = np.asarray(success, dtype=bool)
    d = np.array(distances, dtype=np.float64)
    np.fill_diagonal(d, np.inf)
    out: dict[str, np.ndarray] = {}
    n_success_others = success.sum() - success.astype(int)
    n_failure_others = (~success).sum() - (~success).astype(int)
    out["n_success_others"] = n_success_others.astype(np.int64)
    out["n_failure_others"] = n_failure_others.astype(np.int64)

    order = np.argsort(d, axis=1, kind="stable")[:, : n - 1]
    neighbor_success = success[order]
    sorted_d = np.take_along_axis(d, order, axis=1)
    cumulative = np.cumsum(neighbor_success, axis=1)
    if n > 1:
        out["nn1_success"] = neighbor_success[:, 0].astype(np.int64)
        out["nn1_distance"] = sorted_d[:, 0]
    else:
        out["nn1_success"] = np.full(n, -1, dtype=np.int64)
        out["nn1_distance"] = np.full(n, np.nan)
    for k in config.all_k:
        if n - 1 >= k:
            fraction = cumulative[:, k - 1] / k
        else:
            fraction = np.full(n, np.nan)
        out[f"frac_success_k{k}"] = fraction
        out[f"frac_failure_k{k}"] = 1 - fraction
        out[f"agreement_k{k}"] = np.where(success, fraction, 1 - fraction)
        if k > 1:
            out[f"entropy_k{k}"] = binary_entropy(fraction)

    for name, member in (("success", success), ("failure", ~success)):
        out[f"d_nearest_{name}"] = _nearest_of_class(d, member, 1)
        for k in config.conditioned_counts:
            out[f"mean_d_{name}_k{k}"] = _nearest_of_class(d, member, k)
    out["d_nearest_same"] = np.where(success, out["d_nearest_success"], out["d_nearest_failure"])
    out["d_nearest_opposite"] = np.where(success, out["d_nearest_failure"], out["d_nearest_success"])
    for k in config.separation_ks:
        ds = out["d_nearest_success"] if k == 1 else out[f"mean_d_success_k{k}"]
        df = out["d_nearest_failure"] if k == 1 else out[f"mean_d_failure_k{k}"]
        out[f"sep_k{k}"] = (df - ds) / (df + ds + config.epsilon)
        if k > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"ratio_success_to_failure_k{k}"] = np.where(df > 0, ds / df, np.nan)
    return out


def _stats(values: np.ndarray, percentiles: Sequence[float]) -> dict[str, float]:
    if len(values) == 0:
        keys = ["mean", "median", "std", *[f"p{p:g}" for p in percentiles]]
        return {key: math.nan for key in keys}
    row = {"mean": float(values.mean()), "median": float(np.median(values)), "std": float(values.std())}
    for p, v in zip(percentiles, np.percentile(values, percentiles)):
        row[f"p{p:g}"] = float(v)
    return row


def timestep_metrics(
    distances: np.ndarray,
    success: np.ndarray,
    observations: Mapping[str, np.ndarray],
    config: MetricConfig,
) -> dict[str, float]:
    """One row of task-level metrics for one timestep."""
    success = np.asarray(success, dtype=bool)
    n = len(success)
    n_s, n_f = int(success.sum()), int((~success).sum())
    row: dict[str, float] = {
        "n_active": n,
        "n_success": n_s,
        "n_failure": n_f,
        "success_fraction": n_s / n,
        "failure_fraction": n_f / n,
        "n_pairs_total": n * (n - 1) // 2,
        "n_pairs_success_success": n_s * (n_s - 1) // 2,
        "n_pairs_failure_failure": n_f * (n_f - 1) // 2,
        "n_pairs_success_failure": n_s * n_f,
    }
    suitable = n_s >= config.min_per_class and n_f >= config.min_per_class
    row["suitable"] = float(suitable)

    upper = np.triu_indices(n, k=1)
    pair_distance = np.asarray(distances)[upper]
    first, second = success[upper[0]], success[upper[1]]
    groups = {
        "success_success": pair_distance[first & second],
        "failure_failure": pair_distance[~first & ~second],
        "success_failure": pair_distance[first != second],
    }
    for name, values in groups.items():
        for stat, value in _stats(values, config.percentiles).items():
            row[f"dist_{name}_{stat}"] = value
    within = np.concatenate([groups["success_success"], groups["failure_failure"]])
    row["between_within_ratio"] = (
        float(groups["success_failure"].mean() / within.mean())
        if len(within) and len(groups["success_failure"]) and within.mean() > 0
        else math.nan
    )

    nan = math.nan
    row["prior_failure_others_success_queries"] = n_f / (n - 1) if n > 1 else nan
    row["prior_failure_others_failure_queries"] = (n_f - 1) / (n - 1) if n > 1 else nan
    for k in config.all_k:
        fail_fraction = observations[f"frac_failure_k{k}"]
        agree = observations[f"agreement_k{k}"]
        defined = ~np.isnan(fail_fraction)
        if suitable and defined.all():
            s_mask, f_mask = success, ~success
            nn_tie = observations["nn1_success"] == 0
            predicted_failure = np.where(fail_fraction == 0.5, nn_tie, fail_fraction > 0.5)
            recall_s = float((~predicted_failure[s_mask]).mean())
            recall_f = float(predicted_failure[f_mask].mean())
            prior_f = np.where(success, n_f, n_f - 1) / (n - 1)
            prior_s = 1 - prior_f
            score_f, score_s = fail_fraction / prior_f, (1 - fail_fraction) / prior_s
            corrected_failure = np.where(score_f == score_s, nn_tie, score_f > score_s)
            row[f"knn_auroc_k{k}"] = _auroc(fail_fraction, ~success)
            row[f"recall_success_k{k}"] = recall_s
            row[f"recall_failure_k{k}"] = recall_f
            row[f"balanced_accuracy_k{k}"] = (recall_s + recall_f) / 2
            row[f"balanced_accuracy_prior_corrected_k{k}"] = float(
                (np.mean(~corrected_failure[s_mask]) + np.mean(corrected_failure[f_mask])) / 2
            )
            chance_s = float(np.mean(1 - prior_f[s_mask]))
            chance_f = float(np.mean(prior_f[f_mask]))
            row[f"agreement_k{k}_success_queries"] = float(agree[s_mask].mean())
            row[f"agreement_k{k}_failure_queries"] = float(agree[f_mask].mean())
            row[f"agreement_lift_k{k}_success_queries"] = row[f"agreement_k{k}_success_queries"] - chance_s
            row[f"agreement_lift_k{k}_failure_queries"] = row[f"agreement_k{k}_failure_queries"] - chance_f
            if k > 1:
                entropy = observations[f"entropy_k{k}"]
                row[f"mean_entropy_k{k}_success_queries"] = float(entropy[s_mask].mean())
                row[f"mean_entropy_k{k}_failure_queries"] = float(entropy[f_mask].mean())
        else:
            for name in ("knn_auroc", "recall_success", "recall_failure", "balanced_accuracy",
                         "balanced_accuracy_prior_corrected", "agreement_lift"):
                if name == "agreement_lift":
                    row[f"{name}_k{k}_success_queries"] = row[f"{name}_k{k}_failure_queries"] = nan
                else:
                    row[f"{name}_k{k}"] = nan
            row[f"agreement_k{k}_success_queries"] = row[f"agreement_k{k}_failure_queries"] = nan
            if k > 1:
                row[f"mean_entropy_k{k}_success_queries"] = row[f"mean_entropy_k{k}_failure_queries"] = nan

    for k in config.separation_ks:
        sep = observations[f"sep_k{k}"]
        ok = suitable and not np.isnan(sep).any()
        row[f"separation_auroc_k{k}"] = _auroc(-sep, ~success) if ok else nan
        row[f"separation_mean_success_queries_k{k}"] = float(sep[success].mean()) if ok else nan
        row[f"separation_mean_failure_queries_k{k}"] = float(sep[~success].mean()) if ok else nan
    return row


def _auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    value = auroc(scores, positives)
    return math.nan if value is None else float(value)


def sustained_run_start(flags: np.ndarray, length: int, start: int = 0) -> int | None:
    """Index of the first position >= ``start`` that begins ``length`` consecutive True flags."""
    run = 0
    for i in range(start, len(flags)):
        run = run + 1 if flags[i] else 0
        if run >= length:
            return i - length + 1
    return None


def episode_divergence(
    frames: np.ndarray,
    separation: np.ndarray,
    failure_fraction: np.ndarray,
    episode_length: int,
    config: MetricConfig,
) -> dict[str, Any]:
    """Candidate divergence statistics of one episode from its per-timestep series.

    ``separation`` is the signed separation score (positive = closer to successes); a step is
    failure-like when it is at most ``-threshold`` and success-like when at least ``+threshold``.
    NaN steps never count, so they interrupt a run. A *candidate divergence* is the first step that
    starts ``sustained_steps`` consecutive failure-like steps; a *recovery* is a later run of
    success-like steps. These are candidate events to verify visually, not detected physical failures.
    """
    separation = np.asarray(separation, dtype=np.float64)
    failure_like = separation <= -config.divergence_threshold
    success_like = separation >= config.divergence_threshold
    valid = ~np.isnan(separation)
    start = sustained_run_start(failure_like, config.sustained_steps)
    row: dict[str, Any] = {
        "n_steps": len(frames),
        "n_valid_steps": int(valid.sum()),
        "mean_separation": float(np.nanmean(separation)) if valid.any() else math.nan,
        "min_separation": float(np.nanmin(separation)) if valid.any() else math.nan,
        "fraction_failure_like": float(failure_like[valid].mean()) if valid.any() else math.nan,
        "fraction_success_like": float(success_like[valid].mean()) if valid.any() else math.nan,
    }
    head = separation[: config.initial_steps]
    head = head[~np.isnan(head)]
    row["initial_mean_separation"] = float(head.mean()) if len(head) else math.nan
    row["initial_success_like_fraction"] = float((head > 0).mean()) if len(head) else math.nan
    row["divergence_frame"] = None if start is None else int(frames[start])
    row["diverged"] = start is not None
    if start is None:
        row.update(frames_to_end_from_divergence=None, divergence_fraction_of_episode=None,
                   recovered=False, recovery_frame=None, num_recoveries=0)
    else:
        row["frames_to_end_from_divergence"] = int(episode_length - 1 - frames[start])
        row["divergence_fraction_of_episode"] = float(frames[start] / max(1, episode_length - 1))
        recoveries, position, first = 0, start + config.sustained_steps, None
        while True:
            found = sustained_run_start(success_like, config.sustained_steps, position)
            if found is None:
                break
            recoveries += 1
            first = int(frames[found]) if first is None else first
            position = found + config.sustained_steps
        row.update(recovered=recoveries > 0, recovery_frame=first, num_recoveries=recoveries)
    fraction = np.asarray(failure_fraction, dtype=np.float64)
    nn_start = sustained_run_start(fraction >= config.nn_failure_threshold, config.sustained_steps)
    row["nn_divergence_frame"] = None if nn_start is None else int(frames[nn_start])
    return row


def summarize_task(
    timesteps: Sequence[Mapping[str, float]],
    episodes: Sequence[Mapping[str, Any]],
    config: MetricConfig,
    auroc_level: float = 0.7,
) -> dict[str, Any]:
    """Headline numbers of one task from its timestep and episode tables."""
    k = config.headline_k
    suitable = [row for row in timesteps if row["suitable"]]
    summary: dict[str, Any] = {
        "n_timesteps": len(timesteps),
        "n_suitable_timesteps": len(suitable),
        "n_episodes": len(episodes),
        "n_success_episodes": sum(1 for e in episodes if e["success"]),
        "n_failure_episodes": sum(1 for e in episodes if not e["success"]),
    }

    def mean_of(name: str) -> float:
        values = [row[name] for row in suitable if not math.isnan(row[name])]
        return float(np.mean(values)) if values else math.nan

    for name in (f"knn_auroc_k{k}", f"balanced_accuracy_k{k}", f"balanced_accuracy_prior_corrected_k{k}",
                 f"separation_auroc_k{config.separation_k}", "between_within_ratio"):
        summary[f"mean_{name}"] = mean_of(name)
    auc = np.array([row[f"separation_auroc_k{config.separation_k}"] for row in timesteps], dtype=float)
    frames = np.array([row["timestep"] for row in timesteps])
    start = sustained_run_start(auc >= auroc_level, config.sustained_steps)
    summary["first_sustained_separable_frame"] = None if start is None else int(frames[start])
    summary["separable_auroc_level"] = auroc_level
    for outcome, label in ((False, "failed"), (True, "successful")):
        group = [e for e in episodes if bool(e["success"]) == outcome]
        diverged = [e for e in group if e["diverged"]]
        summary[f"{label}_episodes_diverged_fraction"] = len(diverged) / len(group) if group else math.nan
        summary[f"{label}_episodes_recovered_fraction"] = (
            sum(1 for e in diverged if e["recovered"]) / len(diverged) if diverged else math.nan
        )
        summary[f"{label}_median_divergence_frame"] = (
            float(np.median([e["divergence_frame"] for e in diverged])) if diverged else math.nan
        )
        summary[f"{label}_median_frames_to_end_from_divergence"] = (
            float(np.median([e["frames_to_end_from_divergence"] for e in diverged])) if diverged else math.nan
        )
        valid = [e["initial_mean_separation"] for e in group if not math.isnan(e["initial_mean_separation"])]
        summary[f"{label}_mean_initial_separation"] = float(np.mean(valid)) if valid else math.nan
    return summary
