"""Turn saved distance matrices into the per-observation, per-timestep and per-episode tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from open_badger.analysis.distances.metrics import (
    MetricConfig,
    episode_divergence,
    observation_metrics,
    summarize_task,
    timestep_metrics,
)
from open_badger.analysis.distances.store import DistanceStore


def task_tables(
    store: DistanceStore, task: str, config: MetricConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """``(observations, timesteps, episodes, summary)`` of one task, read from its saved distances."""
    frames = store.frames(task)
    if not frames:
        raise FileNotFoundError(f"No saved distance matrices for task {task!r} under {store.root}.")
    observation_rows, timestep_rows = [], []
    for frame in frames:
        saved = store.load(task, frame)
        success = saved["success"].astype(bool)
        distances = saved["distances"]
        metrics = observation_metrics(distances, success, config)
        n = len(success)
        base = pd.DataFrame(
            {
                "task": task,
                "task_id": int(saved["task_id"]),
                "episode": saved["episodes"],
                "success": success,
                "timestep": int(saved["timestep"]),
                "timestep_index": int(saved["timestep_index"]),
                "episode_length": saved["episode_lengths"],
                "n_active": n,
            }
        )
        base["frames_to_end"] = base["episode_length"] - 1 - base["timestep"]
        base["progress"] = base["timestep"] / np.maximum(1, base["episode_length"] - 1)
        observation_rows.append(pd.concat([base, pd.DataFrame(metrics)], axis=1))
        row = timestep_metrics(distances, success, metrics, config)
        timestep_rows.append(
            {"task": task, "task_id": int(saved["task_id"]), "timestep": int(saved["timestep"]),
             "timestep_index": int(saved["timestep_index"]), **row}
        )
    observations = pd.concat(observation_rows, ignore_index=True)
    timesteps = pd.DataFrame(timestep_rows)

    separation, fraction = f"sep_k{config.separation_k}", f"frac_failure_k{config.headline_k}"
    episode_rows = []
    for episode, group in observations.groupby("episode", sort=True):
        group = group.sort_values("timestep")
        row = episode_divergence(
            group["timestep"].to_numpy(),
            group[separation].to_numpy(),
            group[fraction].to_numpy(),
            int(group["episode_length"].iloc[0]),
            config,
        )
        episode_rows.append(
            {"task": task, "episode": int(episode), "success": bool(group["success"].iloc[0]),
             "episode_length": int(group["episode_length"].iloc[0]), **row}
        )
    episodes = pd.DataFrame(episode_rows)
    summary = summarize_task(
        timesteps.to_dict("records"), episodes.to_dict("records"), config
    )
    summary["task"] = task
    return observations, timesteps, episodes, summary


def macro_timesteps(timesteps: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per absolute timestep: the mean of each metric over the tasks where it is defined and suitable."""
    table = pd.concat(timesteps.values(), ignore_index=True)
    suitable = table[table["suitable"] == 1.0]
    numeric = [c for c in suitable.columns if c not in ("task", "task_id", "timestep", "timestep_index", "suitable")
               and pd.api.types.is_numeric_dtype(suitable[c])]
    grouped = suitable.groupby("timestep")
    macro = grouped[numeric].mean()
    macro["n_tasks_valid"] = grouped.size()
    return macro.reset_index()
