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
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from open_badger.data.returns import OUTCOMES_RELATIVE_PATH

OUTCOME_FIELDS = (
    "source", "policy", "layout_id", "style_id", "length", "split", "original_episode_index",
)


def read_episodes(task_root: Path) -> list[dict[str, Any]]:
    """Episode records of a LeRobot v2.1 task directory."""
    lines = (task_root / "meta" / "episodes.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def is_contiguous(task_root: Path) -> bool:
    """Whether the task's episode indices are 0..N-1 without gaps."""
    indices = [int(e["episode_index"]) for e in read_episodes(task_root)]
    return indices == list(range(len(indices)))


def renumbered_stats(stats: dict[str, Any], episode: int, start: int, length: int) -> dict[str, Any]:
    """Per-episode statistics with the frame and episode index entries renumbered."""
    def entry(low: float, high: float, mean: float, std: float) -> dict[str, list[float]]:
        return {"min": [low], "max": [high], "mean": [mean], "std": [std], "count": [length]}

    updated = dict(stats)
    updated["episode_index"] = entry(episode, episode, episode, 0.0)
    updated["index"] = entry(start, start + length - 1, start + (length - 1) / 2,
                             math.sqrt((length**2 - 1) / 12))
    return updated


def make_contiguous_copy(src: Path, dst: Path) -> Path:
    """Copy a v2.1 task with episodes (and the global frame index) renumbered without gaps.

    Videos are hard-linked when possible. Episodes keep their order, and each record in the copy
    carries ``original_episode_index``.
    """
    info = json.loads((src / "meta" / "info.json").read_text())
    chunk_size = int(info.get("chunks_size", 1000))
    video_keys = [k for k, f in info["features"].items() if f.get("dtype") == "video"]
    episodes = sorted(read_episodes(src), key=lambda e: int(e["episode_index"]))
    stats_by_episode = {
        int(r["episode_index"]): r
        for r in map(json.loads, (src / "meta" / "episodes_stats.jsonl").read_text().splitlines())
    }
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    (partial / "meta").mkdir(parents=True)
    for name in os.listdir(src / "meta"):
        if name not in ("episodes.jsonl", "episodes_stats.jsonl"):
            shutil.copy2(src / "meta" / name, partial / "meta" / name)

    start, new_episodes, new_stats = 0, [], []
    for new, episode in enumerate(episodes):
        old = int(episode["episode_index"])
        old_chunk, new_chunk = old // chunk_size, new // chunk_size
        old_file = src / "data" / f"chunk-{old_chunk:03d}" / f"episode_{old:06d}.parquet"
        table = pq.read_table(old_file)
        length = table.num_rows
        for column, values in (("episode_index", [new] * length), ("index", range(start, start + length))):
            table = table.set_column(
                table.schema.get_field_index(column), column, pa.array(values, pa.int64())
            )
        out = partial / "data" / f"chunk-{new_chunk:03d}" / f"episode_{new:06d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
        for key in video_keys:
            source = src / "videos" / f"chunk-{old_chunk:03d}" / key / f"episode_{old:06d}.mp4"
            target = partial / "videos" / f"chunk-{new_chunk:03d}" / key / f"episode_{new:06d}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        new_episodes.append({**episode, "episode_index": new, "original_episode_index": old})
        record = stats_by_episode[old]
        new_stats.append({**record, "episode_index": new,
                          "stats": renumbered_stats(record["stats"], new, start, length)})
        start += length

    (partial / "meta" / "episodes.jsonl").write_text("\n".join(map(json.dumps, new_episodes)) + "\n")
    (partial / "meta" / "episodes_stats.jsonl").write_text("\n".join(map(json.dumps, new_stats)) + "\n")
    partial.rename(dst)
    return dst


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
        data_file = next((task_root / "data").glob(f"chunk-*/episode_{index:06d}.parquet"))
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
    """Write ``meta/episode_outcomes.json`` for the merged dataset."""
    path = root / OUTCOMES_RELATIVE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"episodes": {str(i): r for i, r in sorted(outcomes.items())}}))
    return path


def codebase_version(root: Path) -> str:
    """LeRobot codebase version of a dataset."""
    return json.loads((root / "meta" / "info.json").read_text())["codebase_version"]


def convert_task(task: str, lerobot_root: Path) -> tuple[dict[int, dict[str, Any]], Path]:
    """Convert one task in place to v3.0: its outcomes (written into the new meta) and final root."""
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

    root = lerobot_root
    if codebase_version(root) == "v2.1" and not is_contiguous(root):
        root = lerobot_root.with_name(lerobot_root.name + "_contiguous")
        if not root.exists():
            print(f"{task}: renumbering episodes into {root.name}")
            make_contiguous_copy(lerobot_root, root)
    outcomes_path = root / OUTCOMES_RELATIVE_PATH
    if codebase_version(root) == "v3.0":
        original = root.with_name(root.name + "_old")
        if original.is_dir():
            outcomes = build_episode_outcomes(original)
            write_outcomes(root, outcomes)
            return outcomes, root
        if not outcomes_path.is_file():
            raise FileNotFoundError(f"{task} is already v3.0 but has no {outcomes_path}.")
        raw = json.loads(outcomes_path.read_text())["episodes"]
        return {int(k): v for k, v in raw.items()}, root
    outcomes = build_episode_outcomes(root)
    convert_dataset(repo_id=f"robocasa/{task}", root=root, push_to_hub=False)
    write_outcomes(root, outcomes)
    return outcomes, root


def source_video(source_dir: Path, camera: str, index: int) -> Path:
    """Path of one camera's video of one episode in a v2.1 dataset."""
    return source_dir / "videos" / f"chunk-{index // 1000:03d}" / camera / f"episode_{index:06d}.mp4"


def split_videos(
    root: Path, outcomes: dict[int, dict[str, Any]], source_dirs: dict[str, Path]
) -> None:
    """Give every episode its own video file, linked from the source video.

    LeRobot's merge joins videos by container duration. These rollout videos run one frame longer
    than their episodes and report a duration one frame longer still, so the merged files have a
    gap after every rollout and frame lookups drift out of sync. One file per episode, with
    offsets of zero, keeps each source timeline untouched.
    """
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    chunk_size = int(info.get("chunks_size", 1000))
    cameras = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    shutil.rmtree(root / "videos")
    for episode, record in outcomes.items():
        for camera in cameras:
            target = root / info["video_path"].format(
                video_key=camera, chunk_index=episode // chunk_size, file_index=episode % chunk_size
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            source = source_video(
                source_dirs[record["task"]], camera, int(record["source_episode_index"])
            )
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        episodes = [int(e) for e in table.column("episode_index").to_pylist()]
        lengths = [outcomes[e]["length"] for e in episodes]
        for camera in cameras:
            columns = {
                f"videos/{camera}/chunk_index": [e // chunk_size for e in episodes],
                f"videos/{camera}/file_index": [e % chunk_size for e in episodes],
                f"videos/{camera}/from_timestamp": [0.0] * len(episodes),
                f"videos/{camera}/to_timestamp": [length / fps for length in lengths],
            }
            for column, values in columns.items():
                table = table.set_column(
                    table.schema.get_field_index(column), column,
                    pa.array(values, table.schema.field(column).type),
                )
        pq.write_table(table, path)


def check_alignment(
    root: Path,
    outcomes: dict[int, dict[str, Any]],
    source_dirs: dict[str, Path],
    per_task: int = 6,
) -> int:
    """Compare merged-video frames with the source videos for episodes spread across each task."""
    from torchcodec.decoders import VideoDecoder

    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    cameras = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    offsets = {}
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path).to_pydict()
        for row, episode in enumerate(table["episode_index"]):
            offsets[int(episode)] = {
                camera: (int(table[f"videos/{camera}/chunk_index"][row]),
                         int(table[f"videos/{camera}/file_index"][row]),
                         float(table[f"videos/{camera}/from_timestamp"][row]))
                for camera in cameras
            }
    by_task: dict[str, list[int]] = {}
    for episode, record in sorted(outcomes.items()):
        by_task.setdefault(record["task"], []).append(episode)
    decoders: dict[Path, Any] = {}
    checked = 0
    for task, episodes in by_task.items():
        step = max(1, len(episodes) // per_task)
        for episode in episodes[::step] + [episodes[-1]]:
            record = outcomes[episode]
            for camera in cameras:
                chunk, file_index, begin = offsets[episode][camera]
                merged = root / info["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file_index)
                decoder = decoders.setdefault(merged, VideoDecoder(str(merged)))
                source = VideoDecoder(str(source_video(
                    source_dirs[task], camera, int(record["source_episode_index"]))))
                start = round(begin * fps)
                last = min(int(record["length"]), source.metadata.num_frames) - 1
                for frame in (0, last):
                    got = decoder.get_frames_at([start + frame]).data.float()
                    want = source.get_frames_at([frame]).data.float()
                    error = float((got - want).abs().mean())
                    if error > 1.0:
                        raise SystemExit(
                            f"alignment failed: {task} episode {episode} {camera} frame {frame} "
                            f"differs from the source video (error {error:.2f})."
                        )
                checked += 1
    return checked


def verify(root: Path, outcomes: dict[int, dict[str, Any]], expected_frames: int) -> None:
    """Check the merged dataset: format version, episode and frame counts, episode lengths and outcomes, and that frames decode."""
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
    """Convert every RoboCasa task to LeRobot v3.0, merge them and write the outcomes."""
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
        outcomes, converted = convert_task(task, root)
        per_task.append((task, outcomes))
        roots.append(converted)

    from lerobot.datasets import aggregate_datasets

    aggregate_datasets(
        repo_ids=[f"robocasa/{task}" for task in tasks],
        aggr_repo_id="robocasa/atomic",
        roots=roots,
        aggr_root=args.output,
    )
    outcomes = merge_outcomes(per_task)
    write_outcomes(args.output, outcomes)
    source_dirs = {task: root.with_name(root.name + "_old") for task, root in zip(tasks, roots, strict=True)}
    missing = [str(path) for path in source_dirs.values() if not path.is_dir()]
    if missing:
        raise SystemExit(f"Original v2.1 videos are needed to rebuild the video files; missing: {missing}")
    split_videos(args.output, outcomes, source_dirs)
    print(f"aligned {check_alignment(args.output, outcomes, source_dirs)} episode videos with their sources")
    verify(args.output, outcomes, sum(r["length"] for r in outcomes.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
