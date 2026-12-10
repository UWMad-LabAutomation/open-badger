"""Human demonstrations (H), successful autonomous rollouts (S) and failed autonomous rollouts (F) of one task.

Every episode must name its source and policy: human demonstrations are ``source == "human"``,
autonomous rollouts ``source == "rollout"`` with a policy name starting with one of the allowed
prefixes. Anything else raises, so no episode is classified by guessing. Rollouts carry the outcome;
a human demonstration without a recorded success also raises, because H is the successful reference.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from open_badger.analysis.common import TaskPlan
from open_badger.training.sweeps import labeled_length

GROUPS = ("H", "S", "F")
SETS = ("all", "train")


def classify_episode(episode: int, record: Mapping[str, Any], policy_prefixes: Sequence[str]) -> str:
    """Population of an episode: ``H`` (successful human), ``S`` or ``F`` (rollout of an allowed policy); raises otherwise."""
    source, policy = record.get("source"), record.get("policy")
    if source not in ("human", "rollout") or not policy:
        raise ValueError(f"Episode {episode} has no known source and policy ({source!r}, {policy!r}); refusing to guess.")
    if source == "human":
        if not record["success"]:
            raise ValueError(f"Human demonstration {episode} is not recorded as successful.")
        return "H"
    if not str(policy).startswith(tuple(policy_prefixes)):
        raise ValueError(f"Rollout {episode} comes from policy {policy!r}, not one of {list(policy_prefixes)}.")
    return "S" if record["success"] else "F"


@dataclass(frozen=True)
class PopulationPlan(TaskPlan):
    """A :class:`TaskPlan` whose episodes are labelled H, S or F and flagged as training-pool members."""

    groups: tuple[str, ...] = ()
    in_train: tuple[bool, ...] = ()
    layouts: tuple[str, ...] = ()

    def members(self, groups: Iterable[str], train_only: bool) -> list[int]:
        """Row positions of the given groups, optionally only training-pool episodes."""
        wanted = set(groups)
        return [i for i, g in enumerate(self.groups) if g in wanted and (self.in_train[i] or not train_only)]

    def rollouts(self, train_only: bool) -> list[int]:
        """Row positions of the autonomous rollouts (``S`` and ``F``)."""
        return self.members(("S", "F"), train_only)

    def humans(self, train_only: bool) -> list[int]:
        """Row positions of the human demonstrations."""
        return self.members(("H",), train_only)


def build_population_plans(
    records: Mapping[int, Mapping[str, Any]], test: Iterable[int], tasks: Sequence[str], task_names: Sequence[str],
    *, anchor_stride: int, horizon: int, policy_prefixes: Sequence[str],
) -> list[PopulationPlan]:
    """One ``PopulationPlan`` per task over every episode, with its group, training-pool flag and layout."""
    test = {int(e) for e in test}
    ids = {name: i for i, name in enumerate(task_names)}
    plans = []
    for task in tasks:
        members = sorted(e for e, r in records.items() if r["task"] == task)
        if not members:
            raise ValueError(f"No episodes belong to task {task!r}.")
        groups = tuple(classify_episode(e, records[e], policy_prefixes) for e in members)
        plans.append(
            PopulationPlan(
                task=task, task_id=ids.get(task, -1), episodes=tuple(members),
                lengths=tuple(labeled_length(records[e]) for e in members),
                success=tuple(bool(records[e]["success"]) for e in members),
                anchor_stride=anchor_stride, horizon=horizon, groups=groups,
                in_train=tuple(records[e]["split"] == "train" and e not in test for e in members),
                layouts=tuple(str(records[e]["layout_id"]) for e in members),
            )
        )
    return plans


def population_counts(plan: PopulationPlan, frame: int, rows: Sequence[int]) -> dict[str, int]:
    """Number of active episodes of each group among ``rows`` at ``frame``."""
    active = set(plan.active(frame))
    return {g: sum(1 for i in rows if i in active and plan.groups[i] == g) for g in GROUPS}


def episode_table(plan: PopulationPlan) -> list[dict[str, Any]]:
    """One row per episode: task, group, labeled length, training-pool flag and layout."""
    return [
        {"task": plan.task, "episode": e, "group": g, "labeled_length": n, "in_train": t, "layout_id": lay}
        for e, g, n, t, lay in zip(plan.episodes, plan.groups, plan.lengths, plan.in_train, plan.layouts, strict=True)
    ]


def speed_summary(plan: PopulationPlan) -> dict[str, dict[str, float]]:
    """Labeled-length statistics of each group."""
    out = {}
    for g in GROUPS:
        lengths = np.array([n for n, group in zip(plan.lengths, plan.groups, strict=True) if group == g], dtype=float)
        if len(lengths):
            out[g] = {"n": int(len(lengths)), "median": float(np.median(lengths)), "q25": float(np.quantile(lengths, 0.25)),
                      "q75": float(np.quantile(lengths, 0.75)), "max": float(lengths.max())}
    return out
