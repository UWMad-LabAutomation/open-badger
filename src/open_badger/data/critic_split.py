"""Write the fixed test split and train-only q01/q99 statistics for the latent critic.

Test episodes are drawn from the dataset's ``train`` split, stratified by task, source and
outcome. Statistics cover the labeled frames (up to first success) of the remaining train
episodes. The file is reused by every run and ablation, so it is never overwritten without
``--force``.

Usage:
    badger critic-split --root datasets/robocasa-atomic
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Mapping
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


def build_split(root: Path, *, fraction: float, seed: int) -> dict[str, Any]:
    """Test episodes and train-only quantile statistics of the dataset at ``root``."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    records = load_episode_records(root / OUTCOMES_RELATIVE_PATH)
    test = select_test_episodes(records, fraction=fraction, seed=seed)
    meta = LeRobotDatasetMetadata("local", root=root)
    spans = selected_episode_lengths(SimpleNamespace(meta=meta, episodes=None))
    outcomes = {e: bool(r["success"]) for e, r in records.items()}
    labeled = effective_episode_lengths(
        spans, outcomes, {e: r.get("first_success_frame") for e, r in records.items()}
    )
    held_out = set(test)
    train = [e for e, r in records.items() if r.get("split") == "train" and e not in held_out]
    stats = quantile_stats(
        read_frame_columns(root, STAT_COLUMNS), {e: (spans[e][0], labeled[e]) for e in train}
    )
    return {
        "seed": seed,
        "test_fraction": fraction,
        "test_episodes": test,
        "num_train_episodes": len(train),
        "stats": stats,
    }


def main(argv: list[str] | None = None) -> None:
    """Write ``meta/critic_split.json``; refuses to overwrite it without ``--force``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default: <root>/meta/critic_split.json.")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing split file.")
    args = parser.parse_args(argv)
    output = args.output or args.root / "meta" / "critic_split.json"
    if output.exists() and not args.force:
        raise SystemExit(f"{output} exists; every ablation must reuse it. Pass --force to replace it.")
    split = build_split(args.root, fraction=args.fraction, seed=args.seed)
    output.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(
        f"Wrote {output}: {len(split['test_episodes'])} test episodes, "
        f"{split['num_train_episodes']} train episodes for statistics."
    )


if __name__ == "__main__":
    main()
