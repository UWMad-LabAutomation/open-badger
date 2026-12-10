"""Offline n-step advantage labels of every action chunk, from a state-value critic and a marginalized action-conditioned one.

Stages (each reads what the earlier ones wrote under ``output_dir``; none trains anything):

* ``counts``  (no critic) episodes and chunks per task, split, source and outcome.
* ``infer``   (GPU) values of every anchor: V(s) of the action-free critic; for the action-conditioned critic Q(s, a) with
  the recorded chunk and V(s) as the mean of Q over recorded chunks of other episodes of the same task, drawn from any frame
  (``_any``) and from the nearest anchor frame (``_frame``).
* ``labels``  ``A(t) = R + V(t+n) - V(t)`` for each value source, with terminal rewards and zero terminal values, the divergence
  phase and loss weight of the chunk, and the train / valid / test split (``advantage_labels.parquet``).
* ``analyze`` distributions of train versus held-out advantages (memorization), value quality, outcome separation after the
  divergence onset, temporal profiles, noise and agreement between critics.
* ``curves``  value and advantage curves with camera frames of a held-out success and failure of the configured tasks.

    python scripts/generate_advantage_labels.py --config configs/analysis/advantages.yaml --stages counts
    python scripts/generate_advantage_labels.py --config configs/analysis/advantages.yaml --stages infer labels analyze curves
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from open_badger.analysis.advantages.curves import stage_curves
from open_badger.analysis.advantages.labels import (
    stage_counts,
    stage_infer,
    stage_labels,
)
from open_badger.analysis.advantages.report import stage_analyze

STAGES = ("counts", "infer", "labels", "analyze", "curves")


def read_config(path: Path) -> dict[str, Any]:
    """Analysis settings from a YAML file."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parser of ``scripts/generate_advantage_labels.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/analysis/advantages.yaml"))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the selected stages in order."""
    args = parse_args(argv)
    config = read_config(args.config)
    out = args.output_dir or Path(config["output_dir"])
    for stage in STAGES:
        if stage not in args.stages:
            continue
        print(f"== {stage}")
        if stage == "counts":
            stage_counts(config, out)
        elif stage == "infer":
            stage_infer(config, out, args.batch_size, args.num_workers)
        elif stage == "labels":
            stage_labels(config, out)
        elif stage == "analyze":
            stage_analyze(config, out)
        else:
            stage_curves(config, out)


if __name__ == "__main__":
    main()
