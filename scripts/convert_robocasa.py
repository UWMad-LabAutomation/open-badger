"""Convert the downloaded RoboCasa pretrain_atomic tasks from LeRobot v2.1 to v3.0 and merge them.

Each task directory ``<source>/<Task>/lerobot`` is converted in place with LeRobot's converter
(the v2.1 original is kept next to it as ``lerobot_old``), the converted tasks are merged into one
dataset at ``--output``, and ``meta/episode_outcomes.json`` is written for the value critic.

The outcomes file records, per episode, ``success``, the ``first_success_frame`` (rollouts keep
running after the task succeeds, so labels must end there), and the episode's source and policy.

  ./container.sh run python3 scripts/convert_robocasa.py \
      --source datasets/robocasa/pretrain_atomic --output datasets/robocasa-atomic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from open_badger.data.returns import OUTCOMES_RELATIVE_PATH

OUTCOME_FIELDS = ("source", "policy", "layout_id", "style_id", "length")


def first_success_frame(parquet_path: Path) -> int | None:
    """Index of the first frame whose ``next.success`` is true, or None if it never is."""
    flags = pq.read_table(parquet_path, columns=["next.success"]).column(0).to_pylist()
    for frame, flag in enumerate(flags):
        if (flag[0] if isinstance(flag, list) else flag):
            return frame
    return None


def build_episode_outcomes(task_root: Path) -> dict[int, dict[str, Any]]:
    """Per-episode outcome records from a v2.1 task directory (before conversion)."""
    outcomes = {}
    for line in (task_root / "meta" / "episodes.jsonl").read_text().splitlines():
        episode = json.loads(line)
        index = int(episode["episode_index"])
        data_file = task_root / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
        first = first_success_frame(data_file)
        if (first is not None) != bool(episode["is_success"]):
            raise ValueError(
                f"{task_root.name} episode {index}: is_success={episode['is_success']} disagrees "
                f"with next.success (first true frame {first})."
            )
        outcomes[index] = {
            "success": bool(episode["is_success"]),
            "first_success_frame": first,
            **{key: episode.get(key) for key in OUTCOME_FIELDS},
        }
    return outcomes


def merge_outcomes(
    per_task: list[tuple[str, dict[int, dict[str, Any]]]],
) -> dict[int, dict[str, Any]]:
    """Concatenate per-task outcomes in order, offsetting episode indices as LeRobot's merge does."""
    merged, offset = {}, 0
    for task, outcomes in per_task:
        if sorted(outcomes) != list(range(len(outcomes))):
            raise ValueError(f"{task}: episode indices must be 0..{len(outcomes) - 1}.")
        for index, record in outcomes.items():
            merged[offset + index] = {**record, "task": task, "source_episode_index": index}
        offset += len(outcomes)
    return merged


def write_outcomes(root: Path, outcomes: dict[int, dict[str, Any]]) -> Path:
    path = root / OUTCOMES_RELATIVE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"episodes": {str(i): r for i, r in sorted(outcomes.items())}}))
    return path


def codebase_version(root: Path) -> str:
    return json.loads((root / "meta" / "info.json").read_text())["codebase_version"]


def convert_task(task: str, lerobot_root: Path) -> dict[int, dict[str, Any]]:
    """Convert one task in place to v3.0 and return its outcomes (written into the new meta)."""
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

    outcomes_path = lerobot_root / OUTCOMES_RELATIVE_PATH
    if codebase_version(lerobot_root) == "v3.0":
        if not outcomes_path.is_file():
            raise FileNotFoundError(f"{task} is already v3.0 but has no {outcomes_path}.")
        raw = json.loads(outcomes_path.read_text())["episodes"]
        return {int(k): v for k, v in raw.items()}
    outcomes = build_episode_outcomes(lerobot_root)
    convert_dataset(repo_id=f"robocasa/{task}", root=lerobot_root, push_to_hub=False)
    write_outcomes(lerobot_root, outcomes)
    return outcomes


def verify(root: Path, outcomes: dict[int, dict[str, Any]], expected_frames: int) -> None:
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset("robocasa/atomic", root=root)
    meta = dataset.meta
    lengths = {int(row["episode_index"]): int(row["length"]) for row in meta.episodes}
    problems = []
    if codebase_version(root) != "v3.0":
        problems.append("output is not v3.0")
    if meta.total_episodes != len(outcomes) or sorted(outcomes) != sorted(lengths):
        problems.append(f"{meta.total_episodes} episodes but {len(outcomes)} outcome records")
    if meta.total_frames != expected_frames:
        problems.append(f"{meta.total_frames} frames, expected {expected_frames}")
    for index, record in outcomes.items():
        if record["length"] != lengths.get(index):
            problems.append(f"episode {index}: length {lengths.get(index)} != {record['length']}")
            break
    starts = {int(row["episode_index"]): int(row["dataset_from_index"]) for row in meta.episodes}
    ends = {int(row["episode_index"]): int(row["dataset_to_index"]) for row in meta.episodes}
    checked = sorted(lengths)[:: max(1, len(lengths) // 20)]
    for episode in checked:
        for frame in (starts[episode], ends[episode] - 1):
            item = dataset[frame]
            if int(item["episode_index"]) != episode:
                problems.append(f"frame {frame} belongs to episode {int(item['episode_index'])}, not {episode}")
            for key in meta.video_keys:
                if not float(item[key].float().mean()) > 0:
                    problems.append(f"{key} frame {frame} of episode {episode} decoded to black")
    print(f"decoded first and last frames of {len(checked)} episodes")
    if problems:
        raise SystemExit("verification failed: " + "; ".join(problems))
    print(f"verified: {meta.total_episodes} episodes, {meta.total_frames} frames, v3.0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Directory holding <Task>/lerobot.")
    parser.add_argument("--output", type=Path, required=True, help="Merged v3.0 dataset to create.")
    parser.add_argument("--tasks", nargs="*", help="Task directory names; default is every task found.")
    args = parser.parse_args(argv)

    tasks = args.tasks or sorted(p.name for p in args.source.iterdir() if (p / "lerobot").is_dir())
    if not tasks:
        raise SystemExit(f"No <Task>/lerobot directories under {args.source}.")
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; remove it or choose another --output.")

    per_task, roots = [], []
    for task in tasks:
        root = args.source / task / "lerobot"
        print(f"converting {task}")
        per_task.append((task, convert_task(task, root)))
        roots.append(root)

    from lerobot.datasets import aggregate_datasets

    aggregate_datasets(
        repo_ids=[f"robocasa/{task}" for task in tasks],
        aggr_repo_id="robocasa/atomic",
        roots=roots,
        aggr_root=args.output,
    )
    outcomes = merge_outcomes(per_task)
    write_outcomes(args.output, outcomes)
    verify(args.output, outcomes, sum(r["length"] for r in outcomes.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
