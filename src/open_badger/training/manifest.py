"""The run manifest: resolved configs, data composition, parameters, normalization and code revision of a run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    ReturnLabeledDataset,
    load_episode_records,
)
from open_badger.training.datasets import held_out_test_episodes


def code_revision(root: Path) -> dict[str, Any]:
    """Commit, whether the tree differs from it (tracked diff hash, changed paths) and the launcher's recorded sha, if any."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), *arguments], capture_output=True, text=True, timeout=60, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout

    status, diff = git("status", "--porcelain"), git("diff", "HEAD")
    commit = (git("rev-parse", "HEAD") or "").strip() or None
    return {
        "commit": commit, "launcher_git_sha": os.environ.get("OPEN_BADGER_GIT_SHA"),
        "dirty": None if status is None else bool(status.strip()),
        "tracked_diff_sha256": None if diff is None else hashlib.sha256(diff.encode()).hexdigest(),
        "changed_paths": [] if not status else [line[3:] for line in status.splitlines()][:200],
    }

def episode_composition(records: Mapping[int, Mapping[str, Any]], episodes: Any) -> dict[str, Any]:
    """Episode counts of a set of episodes by task, source and outcome."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for episode in episodes:
        record = records[int(episode)]
        counts[(str(record["task"]), str(record["source"]), "success" if record["success"] else "failure")] += 1
    by_task: dict[str, dict[str, int]] = {}
    for (task, source, outcome), count in sorted(counts.items()):
        by_task.setdefault(task, {})[f"{source}/{outcome}"] = count
    return {"episodes": sum(counts.values()), "by_task": by_task}

def run_manifest(
    model_config: Mapping[str, Any], data_config: Mapping[str, Any], model: torch.nn.Module, dataset: Dataset,
    validation_sets: Mapping[str, Dataset] | None, *, max_updates: int, repository_root: Path,
) -> dict[str, Any]:
    """Everything needed to reproduce a run and describe it in a report, as one JSON-serializable mapping."""
    source = data_config["source"]
    records = load_episode_records(source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH)
    resolved = dict((data_config.get("validation") or {}).get("resolved_episodes") or {})
    train_episodes = source.get("episodes")
    if train_episodes is None:
        train_episodes = [e for e in records if e not in {x for group in resolved.values() for x in group}]
    parameters = {
        "total": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "by_module": {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()},
    }
    anchors: dict[str, Any] = {"train": len(dataset), "validation": {n: len(d) for n, d in (validation_sets or {}).items()}}
    if hasattr(dataset, "anchor_table"):
        tasks, _ = dataset.anchor_table()
        names = list((model_config.get("input", {}) or {}).get("task_names") or [])
        anchors["train_by_task"] = {names[int(t)]: int((tasks == t).sum()) for t in torch.unique(tasks)}
    supervision = getattr(model, "supervision_identity", lambda: None)()
    return {
        "code": code_revision(repository_root),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "argv": sys.argv},
        "model_config": model_config, "data_config": data_config,
        "return_config": dataset.config.to_dict() if isinstance(dataset, ReturnLabeledDataset) else None,
        "supervision_weighting": supervision, "max_updates": max_updates, "parameters": parameters,
        "normalization": {name: tensor.detach().cpu().tolist() for name, tensor in model.named_buffers() if name.endswith(("_q01", "_q99"))},
        "anchors": anchors,
        "dataset": {
            "train": {**episode_composition(records, train_episodes), "episode_ids": sorted(int(e) for e in train_episodes)},
            "validation": {name: {**episode_composition(records, eps), "episode_ids": sorted(int(e) for e in eps)} for name, eps in resolved.items()},
            "test_episodes": held_out_test_episodes(data_config),
        },
    }

def write_run_manifest(directory: Path, *args: Any, **kwargs: Any) -> Path:
    """Write ``run_manifest.json`` into ``directory`` (arguments as for ``run_manifest``)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    path.write_text(json.dumps(run_manifest(*args, **kwargs), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path
