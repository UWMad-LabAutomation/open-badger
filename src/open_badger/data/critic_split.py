"""Write the fixed test split and train-only q01/q99 statistics for the latent critic.

Test episodes are drawn from the dataset's ``train`` split, stratified by task, source and
outcome. Statistics cover the labeled frames (up to first success) of the remaining train
episodes. The file is reused by every run and ablation, so it is never overwritten without
``--force``.

``--reserve`` keeps a manifest's episodes out of critic training: those already in the test or validation
population stay where they are and the others move from train into the test list; the statistics are recomputed
on what remains and the split is checked for zero overlap.

Usage:
    badger critic-split --root datasets/robocasa-atomic
    badger critic-split --root datasets/robocasa-atomic-17 --reserve outputs/groot/subset.json --output <split.json>
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    effective_episode_lengths,
    load_episode_records,
    read_frame_columns,
    selected_episode_lengths,
)

STAT_COLUMNS = ("observation.state", "action")


def select_test_episodes(
    records: Mapping[int, Mapping[str, Any]], *, fraction: float, seed: int
) -> list[int]:
    """Fixed test episodes: ``fraction`` of the training episodes, stratified by task, source and outcome."""
    strata: dict[tuple, list[int]] = defaultdict(list)
    for episode, record in sorted(records.items()):
        if record.get("split") == "train":
            strata[(record.get("task"), record.get("source"), bool(record["success"]))].append(episode)
    rng = random.Random(seed)
    test = []
    for key in sorted(strata, key=str):
        episodes = strata[key]
        test.extend(rng.sample(episodes, round(len(episodes) * fraction)))
    return sorted(test)


def quantile_stats(
    columns: Mapping[str, np.ndarray], spans: Mapping[int, tuple[int, int]]
) -> dict[str, dict[str, list[float]]]:
    """q01 and q99 of each column over the frames of the given episode spans."""
    rows = np.concatenate([np.arange(start, start + length) for start, length in spans.values()])
    return {
        name: {
            "q01": np.quantile(values[rows], 0.01, axis=0).tolist(),
            "q99": np.quantile(values[rows], 0.99, axis=0).tolist(),
        }
        for name, values in columns.items()
    }


def train_episodes(records: Mapping[int, Mapping[str, Any]], test: Sequence[int]) -> list[int]:
    """Episodes the critic trains on: the dataset's ``train`` split minus the test episodes."""
    held_out = set(test)
    return sorted(e for e, r in records.items() if r.get("split") == "train" and e not in held_out)


def reserve_episodes(
    records: Mapping[int, Mapping[str, Any]], base_test: Sequence[int], reserved: Sequence[int]
) -> tuple[list[int], list[int]]:
    """``(test, moved)``: the test list extended by the reserved episodes that would otherwise train.

    Reserved episodes already in the test or validation population are not touched.
    """
    unknown = sorted(set(reserved) - set(records))
    if unknown:
        raise ValueError(f"Reserved episodes missing from the outcomes file: {unknown[:5]}.")
    base = set(base_test)
    moved = sorted(e for e in set(reserved) if records[e].get("split") == "train" and e not in base)
    return sorted(base | set(moved)), moved


def verify_reserved(
    records: Mapping[int, Mapping[str, Any]], test: Sequence[int], reserved: Sequence[int]
) -> dict[str, int]:
    """Counts of where the reserved episodes sit; raises unless none of them is a critic training episode."""
    train = set(train_episodes(records, test))
    overlap = sorted(set(reserved) & train)
    if overlap:
        raise ValueError(f"{len(overlap)} reserved episodes are critic training episodes: {overlap[:10]}.")
    held_out = set(test)
    in_test = sum(e in held_out for e in set(reserved))
    return {"reserved": len(set(reserved)), "in_test": in_test, "in_validation": len(set(reserved)) - in_test, "train_overlap": 0}


def _statistics(root: Path, records: Mapping[int, Mapping[str, Any]], test: Sequence[int]) -> tuple[list[int], dict[str, Any]]:
    """The training episodes and their train-only quantile statistics."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local", root=root)
    spans = selected_episode_lengths(SimpleNamespace(meta=meta, episodes=None))
    outcomes = {e: bool(r["success"]) for e, r in records.items()}
    labeled = effective_episode_lengths(
        spans, outcomes, {e: r.get("first_success_frame") for e, r in records.items()}
    )
    train = train_episodes(records, test)
    stats = quantile_stats(
        read_frame_columns(root, STAT_COLUMNS), {e: (spans[e][0], labeled[e]) for e in train}
    )
    return train, stats


def build_split(root: Path, *, fraction: float, seed: int) -> dict[str, Any]:
    """Test episodes and train-only quantile statistics of the dataset at ``root``."""
    records = load_episode_records(root / OUTCOMES_RELATIVE_PATH)
    test = select_test_episodes(records, fraction=fraction, seed=seed)
    train, stats = _statistics(root, records, test)
    return {
        "seed": seed,
        "test_fraction": fraction,
        "test_episodes": test,
        "num_train_episodes": len(train),
        "stats": stats,
    }


def build_reserved_split(root: Path, base: Mapping[str, Any], reserved: Sequence[int]) -> dict[str, Any]:
    """``base`` split with the reserved episodes kept out of training, statistics recomputed and overlap verified."""
    records = load_episode_records(root / OUTCOMES_RELATIVE_PATH)
    test, moved = reserve_episodes(records, base["test_episodes"], reserved)
    train, stats = _statistics(root, records, test)
    return {
        **{k: v for k, v in base.items() if k not in ("test_episodes", "num_train_episodes", "stats")},
        "test_episodes": test,
        "moved_to_test": moved,
        "reserved_episodes": sorted(set(reserved)),
        "num_train_episodes": len(train),
        "stats": stats,
        "verification": verify_reserved(records, test, reserved),
    }


def main(argv: list[str] | None = None) -> None:
    """Write ``meta/critic_split.json``; refuses to overwrite it without ``--force``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default: <root>/meta/critic_split.json.")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing split file.")
    parser.add_argument("--reserve", type=Path, help="Episode manifest (``episodes[].episode``) to keep out of critic training.")
    parser.add_argument("--base-split", type=Path, help="Split extended by --reserve. Default: <root>/meta/critic_split.json.")
    args = parser.parse_args(argv)
    if args.reserve and not args.output:
        raise SystemExit("--reserve writes a new split: give --output so the existing split is not replaced.")
    output = args.output or args.root / "meta" / "critic_split.json"
    if output.exists() and not args.force:
        raise SystemExit(f"{output} exists; every ablation must reuse it. Pass --force to replace it.")
    if args.reserve:
        base = json.loads((args.base_split or args.root / "meta" / "critic_split.json").read_text(encoding="utf-8"))
        reserved = [int(e["episode"]) for e in json.loads(args.reserve.read_text(encoding="utf-8"))["episodes"]]
        split = build_reserved_split(args.root, base, reserved)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(split, indent=2), encoding="utf-8")
        print(
            f"Wrote {output}: {len(split['test_episodes'])} test episodes ({len(split['moved_to_test'])} moved from train), "
            f"{split['num_train_episodes']} train episodes; reserved {split['verification']}."
        )
        return
    split = build_split(args.root, fraction=args.fraction, seed=args.seed)
    output.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(
        f"Wrote {output}: {len(split['test_episodes'])} test episodes, "
        f"{split['num_train_episodes']} train episodes for statistics."
    )


if __name__ == "__main__":
    main()
