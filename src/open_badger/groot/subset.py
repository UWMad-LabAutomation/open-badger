"""The fixed episode subset all three GR00T experiments draw from.

Per task: ``human_successes`` successful human demonstrations, ``rollout_successes`` successful rollouts and ``failures``
failed rollouts (5 + 20 + 25 by default). Episodes the critic never trained on come first (``test``,
then ``valid``) and critic training episodes only fill what is missing; ``badger critic-split --reserve`` then moves those
out of critic training. Within a tier the order is a seeded shuffle.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

TIERS = ("test", "valid", "train")
DEFAULT_TASKS = ("PickPlaceCounterToCabinet", "CoffeeSetupMug", "OpenDrawer")


@dataclass(frozen=True)
class SubsetSpec:
    """How many episodes of each kind to draw per task."""

    tasks: tuple[str, ...] = DEFAULT_TASKS
    human_successes: int = 5
    rollout_successes: int = 20
    failures: int = 25
    seed: int = 0


def episode_tier(record: Mapping[str, Any], episode: int, test: set[int]) -> str:
    """``test``, ``valid`` or ``train``: how the critic saw the episode."""
    return "test" if episode in test else "valid" if record.get("split") == "valid" else "train"


def _take(pool: list[tuple[int, str]], count: int, rng: np.random.Generator) -> list[tuple[int, str]]:
    """``count`` episodes of ``pool`` ordered by tier, shuffled within each tier."""
    chosen: list[tuple[int, str]] = []
    for tier in TIERS:
        members = sorted(e for e, t in pool if t == tier)
        chosen += [(members[i], tier) for i in rng.permutation(len(members))]
    if len(chosen) < count:
        raise ValueError(f"Only {len(chosen)} episodes available for {count} requested.")
    return chosen[:count]


def select_subset(records: Mapping[int, Mapping[str, Any]], test: set[int], spec: SubsetSpec) -> dict[str, Any]:
    """The manifest: every chosen episode with its group (``success`` or ``failure``), tier, source and policy."""
    episodes: list[dict[str, Any]] = []
    for index, task in enumerate(spec.tasks):
        rng = np.random.default_rng([spec.seed, index])
        pools: dict[str, list[tuple[int, str]]] = {"human": [], "rollout_success": [], "failure": []}
        for episode, record in records.items():
            if record["task"] != task:
                continue
            tier = episode_tier(record, episode, test)
            if record["success"]:
                pools["human" if record["source"] == "human" else "rollout_success"].append((episode, tier))
            elif record["source"] != "human":
                pools["failure"].append((episode, tier))
        counts = {"human": spec.human_successes, "rollout_success": spec.rollout_successes, "failure": spec.failures}
        for kind, count in counts.items():
            for episode, tier in _take(pools[kind], count, rng):
                record = records[episode]
                episodes.append({
                    "episode": episode, "source_episode": int(record["source_episode_index"]), "task": task,
                    "group": "failure" if kind == "failure" else "success", "source": record["source"],
                    "policy": record["policy"], "success": bool(record["success"]), "tier": tier,
                    "layout_id": record.get("layout_id"), "length": int(record["length"]),
                })
    return {"spec": {**asdict(spec), "tasks": list(spec.tasks)}, "episodes": episodes, "summary": summarize(episodes)}


def summarize(episodes: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Episode counts per task by group, tier, source and policy."""
    out: dict[str, dict[str, int]] = {}
    for task in dict.fromkeys(e["task"] for e in episodes):
        rows = [e for e in episodes if e["task"] == task]
        counts: Counter[str] = Counter()
        for e in rows:
            counts[f"group/{e['group']}"] += 1
            counts[f"tier/{e['tier']}"] += 1
            counts[f"source/{e['source']}"] += 1
            counts[f"policy/{e['policy']}"] += 1
        out[task] = {"episodes": len(rows), **dict(sorted(counts.items()))}
    return out


def episodes_of(manifest: Mapping[str, Any], groups: Sequence[str] = ("success", "failure")) -> list[dict[str, Any]]:
    """Manifest episodes of the given groups (SL trains on ``success`` only, RECAP on both)."""
    return [e for e in manifest["episodes"] if e["group"] in groups]


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``badger groot subset``."""
    parser = argparse.ArgumentParser(prog="badger groot subset", description=__doc__.split("\n\n")[0])
    parser.add_argument("--outcomes", type=Path, default=Path("datasets/robocasa-atomic-17/meta/episode_outcomes.json"))
    parser.add_argument("--split", type=Path, default=Path("datasets/robocasa-atomic-17/meta/critic_split.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/groot/subset.json"))
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--human-successes", type=int, default=SubsetSpec.human_successes)
    parser.add_argument("--rollout-successes", type=int, default=SubsetSpec.rollout_successes)
    parser.add_argument("--failures", type=int, default=SubsetSpec.failures)
    parser.add_argument("--seed", type=int, default=SubsetSpec.seed)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write the subset manifest and print its composition."""
    args = build_parser().parse_args(argv)
    records = {int(k): v for k, v in json.loads(args.outcomes.read_text(encoding="utf-8"))["episodes"].items()}
    test = {int(e) for e in json.loads(args.split.read_text(encoding="utf-8"))["test_episodes"]}
    spec = SubsetSpec(tuple(args.tasks), args.human_successes, args.rollout_successes, args.failures, args.seed)
    manifest = select_subset(records, test, spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for task, counts in manifest["summary"].items():
        print(task, json.dumps(counts))
    print(f"{len(manifest['episodes'])} episodes -> {args.output}")
    return 0
