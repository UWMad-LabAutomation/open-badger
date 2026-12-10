"""LeRobot dataset preparation utilities."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets import write_stats
from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def ensure_quantile_stats(
    dataset: Any,
    feature_names: Sequence[str] = ("observation.state", "action"),
    *,
    batch_size: int = 8192,
    force: bool = False,
) -> tuple[str, ...]:
    """Compute and persist quantile statistics from raw tabular features.

    By default only missing quantiles are computed. LeRobot aggregates stored quantiles across
    episodes as a count-weighted mean of per-episode quantiles, which is not the quantile of the
    combined data and can be far too narrow when episodes cover different regions. ``force``
    recomputes the requested features' quantiles from every frame, replacing stored values.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    stats = dataset.meta.stats or {}
    missing = [
        name
        for name in feature_names
        if force
        or not isinstance(stats.get(name), dict)
        or stats[name].get("q01") is None
        or stats[name].get("q99") is None
    ]
    if not missing:
        return ()

    available_features = set(dataset.features)
    unknown = set(missing).difference(available_features)
    if unknown:
        raise KeyError(f"Dataset is missing requested features: {sorted(unknown)}.")

    accumulators = {name: RunningQuantileStats() for name in missing}
    rows = dataset.hf_dataset.select_columns(missing).with_format("numpy")
    for batch in rows.iter(batch_size=batch_size):
        for name, accumulator in accumulators.items():
            values = np.asarray(batch[name])
            if values.dtype.kind not in "biuf":
                raise TypeError(f"Feature {name!r} must contain numeric values.")
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            accumulator.update(values)

    updated_stats = deepcopy(stats)
    for name, accumulator in accumulators.items():
        computed = accumulator.get_statistics()
        feature_stats = updated_stats.setdefault(name, {})
        feature_stats.update(
            {
                key: value
                for key, value in computed.items()
                if key.startswith("q") and key[1:].isdigit()
            }
        )

    metadata_root = Path(dataset.meta.root)
    write_stats(updated_stats, metadata_root)
    dataset.meta.stats = updated_stats
    return tuple(missing)


def main(argv: list[str] | None = None) -> None:
    """Open a dataset from Hugging Face or disk and ensure its quantile statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("huggingface", "local"),
        default="huggingface",
        help="Download from Hugging Face or prepare a dataset already on disk.",
    )
    parser.add_argument("--dataset-id", required=True, help="LeRobot dataset ID.")
    parser.add_argument("--data-root", type=Path, help="Dataset directory or download destination.")
    parser.add_argument("--revision", help="Hugging Face dataset revision.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Number of raw rows per batch while computing statistics.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute exact state/action quantiles even if present. LeRobot's stored "
        "quantiles are per-episode averages and can be badly off; the original stats.json is "
        "kept once as stats.json.orig.",
    )
    args = parser.parse_args(argv)

    if args.backend == "local" and args.data_root is None:
        parser.error("--data-root is required with --backend local.")
    if (
        args.backend == "local"
        and args.data_root is not None
        and not (args.data_root / "meta" / "info.json").is_file()
    ):
        parser.error(f"LeRobot metadata not found under local data root: {args.data_root}")

    dataset = LeRobotDataset(
        repo_id=args.dataset_id,
        root=args.data_root,
        revision=args.revision,
    )
    stats_file = Path(dataset.meta.root) / "meta" / "stats.json"
    backup = stats_file.with_name("stats.json.orig")
    if args.recompute and stats_file.is_file() and not backup.exists():
        shutil.copy2(stats_file, backup)
    updated = ensure_quantile_stats(dataset, batch_size=args.batch_size, force=args.recompute)
    if updated:
        print(
            f"Computed and saved quantile statistics for {', '.join(updated)} "
            f"under {dataset.meta.root}."
        )
    else:
        print(f"Quantile statistics already exist under {dataset.meta.root}.")
