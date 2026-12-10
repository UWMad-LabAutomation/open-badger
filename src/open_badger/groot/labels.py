"""Advantage labels of the subset's anchor chunks: the binary conditioning label, the divergence weight, and threshold proposals.

Every sample is one critic anchor: the action chunk starting at ``anchor_frame``. ``A(t) = R(t:t+16) + V(t+16) - V(t)``
comes from ``advantage_labels.parquet`` (``badger analyze advantages``). RECAP and RECAP+ share one label table; only
the ``weight`` column is read by RECAP+ and it is 1 for RECAP.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.advantages.nstep import (
    BEFORE,
    CHUNK_PHASES,
    chunk_phase,
    phase_weights,
)
from open_badger.groot.subset import episodes_of

POSITIVE, NEGATIVE = 1, 0
INDICATOR_TEXT = {POSITIVE: "Advantage: positive", NEGATIVE: "Advantage: negative"}
DEFAULT_WEIGHTS = {"before": 0.25, "crossing": 1.0, "after": 1.0, "no_onset": 1.0}
HORIZON = 16
LABEL_COLUMNS = ("task", "episode", "source_episode", "anchor_frame", "advantage", "label", "chunk_phase", "weight", "source", "group", "tier")


def load_anchor_table(parquet: Path, manifest: Mapping[str, Any], value_source: str = "state_value") -> pd.DataFrame:
    """The parquet rows of the subset's episodes, one per anchor, joined with the manifest's group, tier and source episode."""
    table = pd.read_parquet(parquet)
    table = table[table.value_source == value_source]
    if table.empty:
        raise ValueError(f"No rows for value source {value_source!r}; present: {sorted(pd.read_parquet(parquet).value_source.unique())}.")
    chosen = pd.DataFrame(episodes_of(manifest))[["episode", "source_episode", "group", "tier"]]
    merged = table.drop(columns=["tier"], errors="ignore").merge(chosen, on="episode", how="inner")
    missing = set(chosen.episode) - set(merged.episode)
    if missing:
        raise ValueError(f"{len(missing)} subset episodes have no advantage rows (first: {sorted(missing)[:5]}).")
    return merged.sort_values(["task", "episode", "anchor_frame"], ignore_index=True)


def divergence_weights(table: pd.DataFrame, weights: Mapping[str, float] | None = None) -> np.ndarray:
    """RECAP+ weight of every chunk from its position relative to its task's divergence onset."""
    phase = chunk_phase(table.anchor_frame.to_numpy(), table.labeled_length.to_numpy(), HORIZON, table.onset.to_numpy())
    return phase_weights(phase, {**DEFAULT_WEIGHTS, **(weights or {})})


def make_labels(
    table: pd.DataFrame,
    epsilon: Mapping[str, float | None],
    weights: Mapping[str, float] | None = None,
    force_human_positive: bool = True,
) -> pd.DataFrame:
    """Binary labels ``I = 1[A > epsilon_task]`` and divergence weights; human chunks are positive when ``force_human_positive``."""
    missing = [t for t in table.task.unique() if epsilon.get(t) is None]
    if missing:
        raise ValueError(f"Advantage thresholds are not set for {missing}; run `badger groot thresholds` and fill `labels.epsilon`.")
    eps = table.task.map(lambda t: float(epsilon[t])).to_numpy()
    label = (table.advantage.to_numpy() > eps).astype(np.int64)
    if force_human_positive:
        label[(table.source == "human").to_numpy()] = POSITIVE
    out = table.copy()
    out["label"] = label
    out["weight"] = divergence_weights(table, weights)
    out["chunk_phase"] = [CHUNK_PHASES[i] for i in chunk_phase(table.anchor_frame.to_numpy(), table.labeled_length.to_numpy(), HORIZON, table.onset.to_numpy())]
    return out[[c for c in LABEL_COLUMNS if c in out.columns]]


def label_summary(labels: pd.DataFrame) -> pd.DataFrame:
    """Chunks, positive fraction and mean weight per task and source."""
    return labels.groupby(["task", "source", "group"]).agg(chunks=("label", "size"), positive=("label", "mean"), mean_weight=("weight", "mean"), before=("chunk_phase", lambda s: float((s == "before").mean()))).reset_index()


def propose_thresholds(table: pd.DataFrame, positive_fractions: Sequence[float] = (0.3, 0.4, 0.5)) -> pd.DataFrame:
    """Per-task epsilon that makes a given fraction of the subset's rollout chunks positive, with what each choice labels.

    The RECAP paper sets epsilon so that about 30% of pre-training data and about 40% of fine-tuning rollouts are positive.
    """
    rows = []
    for task, group in table.groupby("task"):
        rollout = group[group.source == "rollout"]
        advantage = rollout.advantage.to_numpy()
        for fraction in positive_fractions:
            epsilon = float(np.quantile(advantage, 1.0 - fraction))
            positive = group.advantage > epsilon
            rows.append({
                "task": task, "target_positive": fraction, "epsilon": epsilon,
                "rollout_positive": float((rollout.advantage > epsilon).mean()),
                "success_episodes_positive": float(positive[(group.group == "success") & (group.source == "rollout")].mean()),
                "failure_episodes_positive": float(positive[group.group == "failure"].mean()),
                "human_positive_unforced": float(positive[group.source == "human"].mean()),
                "before_onset_positive": float(positive[group.chunk_phase == CHUNK_PHASES[BEFORE]].mean()),
                "after_onset_positive": float(positive[group.chunk_phase == "after"].mean()) if (group.chunk_phase == "after").any() else float("nan"),
                "chunks": int(len(group)), "rollout_chunks": int(len(rollout)),
            })
    return pd.DataFrame(rows)


def advantage_quantiles(table: pd.DataFrame) -> pd.DataFrame:
    """Advantage quantiles per task, source and seen/unseen split of the subset (return units; one return bin is 10.5)."""
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    out = table.groupby(["task", "source"]).advantage.quantile(qs).unstack().reset_index()
    out.columns = [str(c) for c in out.columns]
    return out


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``badger groot thresholds``."""
    parser = argparse.ArgumentParser(prog="badger groot thresholds", description="Propose per-task advantage thresholds from the subset's advantages.")
    parser.add_argument("--labels", type=Path, default=Path("outputs/advantage_labels/advantage_labels.parquet"))
    parser.add_argument("--subset", type=Path, default=Path("outputs/groot/subset.json"))
    parser.add_argument("--value-source", default="state_value")
    parser.add_argument("--positive-fractions", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    parser.add_argument("--output", type=Path, default=Path("outputs/groot/threshold_proposals.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the advantage distributions and threshold candidates of the subset and write the candidates to CSV."""
    args = build_parser().parse_args(argv)
    manifest = json.loads(args.subset.read_text(encoding="utf-8"))
    table = load_anchor_table(args.labels, manifest, args.value_source)
    proposals = propose_thresholds(table, args.positive_fractions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    proposals.to_csv(args.output, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("advantage quantiles (return units):\n", advantage_quantiles(table).to_string(index=False), sep="")
        print("\nthreshold candidates:\n", proposals.to_string(index=False), sep="")
    print(f"\n{len(table)} chunks of {table.episode.nunique()} episodes -> {args.output}")
    return 0
