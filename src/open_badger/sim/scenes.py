"""Recorded scenes: which ones each policy is evaluated on, and the files that rebuild them.

Per task the manifest holds the subset's episodes (``split: train``, the scenes the VLA trained on) and ``heldout_per_task``
other recorded episodes (``split: heldout``), drawn with a seeded shuffle. Every policy runs the same scenes in the same order.

    badger sim scenes --config configs/evaluation/sim.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from open_badger.config import read_config

# Environment action order (the composite controller's): end-effector position and rotation, gripper, base motion, mode.
ENV_ACTION_ORDER = {
    "end_effector_position": (0, 3),
    "end_effector_rotation": (3, 6),
    "gripper_close": (6, 7),
    "base_motion": (7, 11),
    "control_mode": (11, 12),
}


def episode_dir(dataset: Path, episode: int) -> Path:
    return Path(dataset) / "extras" / f"episode_{episode:06d}"


def read_episode_records(dataset: Path) -> dict[int, dict[str, Any]]:
    """``meta/episodes.jsonl`` by episode index: source, policy, outcome, layout and style of every recorded episode."""
    records = {}
    with (Path(dataset) / "meta" / "episodes.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record["episode_index"])] = record
    return records


def scene_entry(task: str, episode: int, split: str, record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "task": task, "episode": int(episode), "split": split,
        "source": record.get("source"), "policy": record.get("policy"), "recorded_success": record.get("is_success"),
        "layout_id": record.get("layout_id"), "style_id": record.get("style_id"), "length": record.get("length"),
    }


def select_scenes(
    subset: Mapping[str, Any], records: Mapping[str, Mapping[int, Mapping[str, Any]]], heldout_per_task: int, seed: int,
) -> list[dict[str, Any]]:
    """The subset's episodes of each task, then ``heldout_per_task`` recorded episodes outside the subset."""
    scenes: list[dict[str, Any]] = []
    for index, (task, task_records) in enumerate(records.items()):
        trained = sorted(int(e["source_episode"]) for e in subset["episodes"] if e["task"] == task)
        missing = [e for e in trained if e not in task_records]
        if missing:
            raise ValueError(f"{task}: subset episodes missing from the dataset: {missing[:5]}")
        scenes += [scene_entry(task, e, "train", task_records[e]) for e in trained]
        pool = sorted(set(task_records) - set(trained))
        if len(pool) < heldout_per_task:
            raise ValueError(f"{task}: only {len(pool)} recorded episodes outside the subset for {heldout_per_task} requested.")
        order = np.random.default_rng([seed, index]).permutation(len(pool))[:heldout_per_task]
        scenes += [scene_entry(task, pool[i], "heldout", task_records[pool[i]]) for i in sorted(order)]
    return scenes


def summarize(scenes: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for scene in scenes:
        counts.setdefault(scene["task"], Counter())[f"{scene['split']}/{scene['source']}/{'success' if scene['recorded_success'] else 'failure'}"] += 1
    return {task: dict(sorted(c.items())) for task, c in counts.items()}


def load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["scenes"]


def env_kwargs(dataset: Path) -> dict[str, Any]:
    """The recorded environment arguments (robot, controller configs, splits) of a task dataset."""
    meta = json.loads((Path(dataset) / "extras" / "dataset_meta.json").read_text(encoding="utf-8"))
    kwargs = dict(meta["env_args"]["env_kwargs"])
    kwargs["env_name"] = meta["env_args"]["env_name"]
    return kwargs


def read_states(dataset: Path, episode: int) -> np.ndarray:
    with np.load(episode_dir(dataset, episode) / "states.npz") as data:
        return data["states"]


def read_model_xml(dataset: Path, episode: int) -> str:
    with gzip.open(episode_dir(dataset, episode) / "model.xml.gz", "rb") as handle:
        return handle.read().decode("utf-8")


def read_ep_meta(dataset: Path, episode: int) -> dict[str, Any]:
    return json.loads((episode_dir(dataset, episode) / "ep_meta.json").read_text(encoding="utf-8"))


def to_env_actions(actions: np.ndarray, modality: Mapping[str, Any]) -> np.ndarray:
    """Dataset actions (``meta/modality.json`` order) in the environment's action order."""
    out = np.zeros_like(actions)
    for key, (start, end) in ENV_ACTION_ORDER.items():
        info = modality["action"][key]
        out[:, start:end] = actions[:, info["start"]:info["end"]]
    return out


def read_episode_table(dataset: Path, episode: int) -> Any:
    """The episode's parquet rows (actions, success flags)."""
    import pyarrow.parquet as pq

    files = sorted(Path(dataset).glob(f"data/*/episode_{episode:06d}.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet file for episode {episode} under {dataset}/data")
    return pq.read_table(files[0])


def read_env_actions(dataset: Path, episode: int) -> np.ndarray:
    table = read_episode_table(dataset, episode)
    actions = np.stack([np.asarray(a, dtype=np.float64) for a in table.column("action").to_pylist()])
    modality = json.loads((Path(dataset) / "meta" / "modality.json").read_text(encoding="utf-8"))
    return to_env_actions(actions, modality)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="badger sim scenes", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/sim.yaml"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = read_config(args.config)
    settings = config["scenes"]
    subset = json.loads(Path(settings["subset"]).read_text(encoding="utf-8"))
    records = {task: read_episode_records(Path(spec["dataset"])) for task, spec in config["tasks"].items()}
    scenes = select_scenes(subset, records, int(settings["heldout_per_task"]), int(settings["seed"]))
    manifest = {"config": {k: settings[k] for k in ("subset", "heldout_per_task", "seed")}, "summary": summarize(scenes), "scenes": scenes}
    out = Path(settings["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["summary"], indent=2))
    print(f"{len(scenes)} scenes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
