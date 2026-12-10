"""Summary tables over the advantage labels: distributions, memorization, value quality, separation, profiles, noise and agreement."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.advantages.labels import (
    GROUPS,
    OUTCOMES,
    SOURCES,
    job_settings,
)
from open_badger.analysis.common import correlation
from open_badger.evaluation.metrics import advantage_summary, auroc


def select(df: pd.DataFrame, *, group: str | None = None, task: str = "ALL", source: str = "all", outcome: str = "all", nonterminal: bool = False) -> pd.DataFrame:
    """Rows of one split group, task, source and outcome, optionally only non-terminal chunks."""
    mask = np.ones(len(df), bool)
    if group is not None:
        mask &= df.split.isin(GROUPS[group]).to_numpy()
    if task != "ALL":
        mask &= (df.task == task).to_numpy()
    if source != "all":
        mask &= (df.source == source).to_numpy()
    if outcome != "all":
        mask &= (df.outcome == outcome).to_numpy()
    if nonterminal:
        mask &= ~df.terminal.to_numpy()
    return df[mask]


def distribution_table(df: pd.DataFrame, tasks: list[str], near: float) -> pd.DataFrame:
    """Advantage distribution of each value source, split group and task."""
    rows = []
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            g = select(d, group=group)
            for task in ("ALL", *tasks):
                gt = select(g, task=task)
                for source in SOURCES:
                    for outcome in OUTCOMES:
                        for nonterminal in (False, True):
                            s = select(gt, source=source, outcome=outcome, nonterminal=nonterminal)
                            if len(s):
                                a = s.advantage.to_numpy()
                                rows.append({"value_source": vs, "group": group, "task": task, "source": source, "outcome": outcome,
                                             "chunks": "nonterminal" if nonterminal else "all", "episodes": s.episode.nunique(),
                                             **advantage_summary(a, near), "mean_abs": float(np.abs(a).mean())})
    return pd.DataFrame(rows)

def memorization_table(df: pd.DataFrame, tasks: list[str], near: float) -> pd.DataFrame:
    """Training versus held-out advantage spread and value error: collapse toward zero on training episodes shows memorization."""
    rows = []
    for vs, d in df.groupby("value_source"):
        for task in ("ALL", *tasks):
            for source in SOURCES:
                for outcome in OUTCOMES:
                    for nonterminal in (True, False):
                        sides = {g: select(d, group=g, task=task, source=source, outcome=outcome, nonterminal=nonterminal) for g in ("train", "unseen")}
                        if min(len(s) for s in sides.values()) < 10:
                            continue
                        row = {"value_source": vs, "task": task, "source": source, "outcome": outcome, "chunks": "nonterminal" if nonterminal else "all"}
                        for g, s in sides.items():
                            a, v, r = s.advantage.to_numpy(), s.value.to_numpy(), s.mc_return.to_numpy()
                            row.update({f"n_{g}": len(s), f"adv_std_{g}": float(a.std()), f"adv_mean_abs_{g}": float(np.abs(a).mean()),
                                        f"near_zero_{g}": float((np.abs(a) <= near).mean()), f"value_mae_{g}": float(np.abs(v - r).mean()),
                                        f"value_corr_{g}": correlation(v, r)})
                        row.update({
                            "adv_std_ratio_train_over_unseen": row["adv_std_train"] / row["adv_std_unseen"] if row["adv_std_unseen"] else float("nan"),
                            "near_zero_gap_train_minus_unseen": row["near_zero_train"] - row["near_zero_unseen"],
                            "value_mae_gap_unseen_minus_train": row["value_mae_unseen"] - row["value_mae_train"],
                        })
                        rows.append(row)
    return pd.DataFrame(rows)

def value_quality_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Error of the value estimate against the return, and for Q-based sources the action sensitivity that validates marginalizing."""
    rows = []
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            for task in ("ALL", *tasks):
                s = select(d, group=group, task=task, source="rollout")
                if not len(s):
                    continue
                v, r = s.value.to_numpy(), s.mc_return.to_numpy()
                row = {"value_source": vs, "group": group, "task": task, "chunks": len(s), "value_mae": float(np.abs(v - r).mean()),
                       "value_bias": float((v - r).mean()), "value_corr": correlation(v, r)}
                if s.q_recorded.notna().any():
                    q = s.q_recorded.to_numpy()
                    row.update({"q_recorded_mae": float(np.abs(q - r).mean()), "q_recorded_corr": correlation(q, r),
                                "mean_abs_q_minus_value": float(np.abs(q - v).mean()), "value_action_std": float(s.value_action_std.mean())})
                rows.append(row)
    return pd.DataFrame(rows)

def separation_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Do advantages of autonomous successes exceed those of failures, by position relative to the divergence onset?"""
    rows = []
    positions = {"all": None, "before": ("before",), "post": ("crossing", "after")}
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            for task in ("ALL", *tasks):
                s = select(d, group=group, task=task, source="rollout", nonterminal=True)
                for position, phases in positions.items():
                    p = s if phases is None else s[s.chunk_phase.isin(phases)]
                    ok = p.outcome.to_numpy() == "success"
                    if ok.sum() < 5 or (~ok).sum() < 5:
                        continue
                    per_episode = p.groupby("episode").agg(advantage=("advantage", "mean"), outcome=("outcome", "first"))
                    episode_ok = (per_episode.outcome == "success").to_numpy()
                    a = p.advantage.to_numpy()
                    rows.append({
                        "value_source": vs, "group": group, "task": task, "position": position, "chunks": len(p),
                        "episodes_success": int(episode_ok.sum()), "episodes_failure": int((~episode_ok).sum()),
                        "mean_advantage_success": float(a[ok].mean()), "mean_advantage_failure": float(a[~ok].mean()),
                        "positive_fraction_success": float((a[ok] > 0).mean()), "positive_fraction_failure": float((a[~ok] > 0).mean()),
                        "chunk_auroc_advantage": auroc(a, ok), "chunk_auroc_value": auroc(p.value.to_numpy(), ok),
                        "episode_auroc_mean_advantage": auroc(per_episode.advantage.to_numpy(), episode_ok),
                    })
    return pd.DataFrame(rows)

def profile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean value, return and advantage of autonomous rollouts by task, outcome and anchor frame (and frame relative to the onset)."""
    rows = []
    for vs, d in df[df.source == "rollout"].groupby("value_source"):
        for group in ("train", "unseen"):
            g = select(d, group=group)
            table = (g.groupby(["task", "outcome", "anchor_frame"]).agg(
                chunks=("advantage", "size"), onset=("onset", "first"), mean_value=("value", "mean"), mean_return=("mc_return", "mean"),
                mean_advantage=("advantage", "mean"), positive_fraction=("advantage", lambda a: float((a > 0).mean())),
                mean_weight=("divergence_weight", "mean")).reset_index())
            table.insert(0, "group", group)
            table.insert(0, "value_source", vs)
            table["frame_from_onset"] = table.anchor_frame - table.onset
            rows.append(table)
    return pd.concat(rows, ignore_index=True)

def noise_table(df: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Sign flips and lag-1 correlation of the advantage between consecutive nonterminal chunks of an episode."""
    rows = []
    for vs, d in df.groupby("value_source"):
        d = d[~d.terminal]
        nxt = d[["episode", "anchor_frame", "advantage"]].assign(anchor_frame=lambda x: x.anchor_frame - stride)
        paired = d.merge(nxt, on=["episode", "anchor_frame"], suffixes=("", "_next"))
        for group in GROUPS:
            for source in SOURCES:
                p = select(paired, group=group, source=source)
                if len(p) > 10:
                    a, b = p.advantage.to_numpy(), p.advantage_next.to_numpy()
                    rows.append({"value_source": vs, "group": group, "source": source, "pairs": len(p), "sign_flip_rate": float((np.sign(a) != np.sign(b)).mean()),
                                 "lag1_corr": correlation(a, b)})
    return pd.DataFrame(rows)

def agreement_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Agreement of the advantages (and values) of every pair of value sources on the same chunks."""
    names = sorted(df.value_source.unique())
    rows = []
    index = ["episode", "anchor_frame", "task", "source", "split"]
    nonterminal = df[~df.terminal]
    wide = nonterminal.pivot_table(index=index, columns="value_source", values="advantage").reset_index().merge(
        nonterminal.pivot_table(index=index, columns="value_source", values="value").reset_index(), on=index, suffixes=("", "__value"))
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for group in GROUPS:
                for task in ("ALL", *tasks):
                    s = wide[wide.split.isin(GROUPS[group]) & ((wide.task == task) if task != "ALL" else True)].dropna(subset=[first, second])
                    if len(s) < 20:
                        continue
                    a, b = s[first].to_numpy(), s[second].to_numpy()
                    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
                    rows.append({"first": first, "second": second, "group": group, "task": task, "chunks": len(s), "advantage_pearson": correlation(a, b),
                                 "advantage_spearman": correlation(ra, rb), "sign_agreement": float((np.sign(a) == np.sign(b)).mean()),
                                 "mean_abs_difference": float(np.abs(a - b).mean()),
                                 "value_pearson": correlation(s[f"{first}__value"].to_numpy(), s[f"{second}__value"].to_numpy())})
    return pd.DataFrame(rows)

def stage_analyze(config: Mapping[str, Any], out: Path) -> None:
    """Write and print every summary table of the advantage labels."""
    settings = job_settings(config)
    df = pd.read_parquet(out / "advantage_labels.parquet")
    tasks, near = settings["tasks"], float(config["advantage"]["near_zero"])
    directory = out / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "advantage_distribution": distribution_table(df, tasks, near), "memorization": memorization_table(df, tasks, near),
        "value_quality": value_quality_table(df, tasks), "outcome_separation": separation_table(df, tasks), "temporal_profile": profile_table(df),
        "noise": noise_table(df, settings["stride"]), "agreement": agreement_table(df, tasks),
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    show = lambda t, **kw: t.to_string(index=False, float_format=lambda x: f"{x:.3f}", **kw)  # noqa: E731
    mem = tables["memorization"]
    print("memorization, autonomous, nonterminal chunks, all tasks:")
    print(show(mem[(mem.task == "ALL") & (mem.source == "rollout") & (mem.outcome == "all") & (mem.chunks == "nonterminal")][
        ["value_source", "n_train", "n_unseen", "adv_std_train", "adv_std_unseen", "adv_std_ratio_train_over_unseen", "near_zero_train", "near_zero_unseen",
         "value_mae_train", "value_mae_unseen"]]))
    sep = tables["outcome_separation"]
    print("\nautonomous success vs failure after the onset, held-out, all tasks:")
    print(show(sep[(sep.group == "unseen") & (sep.task == "ALL") & (sep.position == "post")][
        ["value_source", "chunks", "mean_advantage_success", "mean_advantage_failure", "chunk_auroc_advantage", "chunk_auroc_value", "episode_auroc_mean_advantage"]]))
    print(f"\ntables written to {directory}")
