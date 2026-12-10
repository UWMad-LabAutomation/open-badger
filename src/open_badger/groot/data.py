"""Training samples for GR00T: official LeRobot loader and transforms restricted to the subset's anchor chunks.

A sample is ``(task, source episode, anchor frame)``. The video, state and action pipeline is the official
``panda_omron`` data config (crop, resize, colour jitter, normalization) with the *checkpoint's* normalization statistics.
For RECAP the sample also carries the prompt with the advantage indicator appended to the task instruction.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from open_badger.groot.labels import INDICATOR_TEXT

LANGUAGE_KEY = "annotation.human.task_description"
EMBODIMENT = "new_embodiment"
CONDITIONED_KEY = "eagle_content_cond"


def append_indicator(prompt: str, instruction: str, label: int) -> str:
    """``prompt`` (the rendered chat) with the advantage indicator on a new line after the task instruction."""
    end = prompt.rfind(instruction)
    if end < 0:
        raise ValueError(f"Instruction {instruction!r} not found in the rendered prompt.")
    end += len(instruction)
    return f"{prompt[:end]}\n{INDICATOR_TEXT[int(label)]}{prompt[end:]}"


def checkpoint_metadata(checkpoint: Path) -> Any:
    """The checkpoint's ``DatasetMetadata`` (normalization statistics and modalities) of the GR00T embodiment."""
    from gr00t.data.schema import DatasetMetadata

    payload = json.loads((checkpoint / "experiment_cfg" / "metadata.json").read_text(encoding="utf-8"))
    return DatasetMetadata.model_validate(payload[EMBODIMENT])


def build_task_datasets(roots: Mapping[str, Path], checkpoint: Path, video_backend: str = "opencv") -> dict[str, Any]:
    """One official ``LeRobotSingleDataset`` per task, normalized with the checkpoint's statistics.

    The official loader would recompute statistics from the dataset and write ``meta/stats.json`` into it; here the
    checkpoint's metadata replaces that step, so nothing is computed or written and the normalization is the pre-training one.
    """
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.experiment.data_config import DATA_CONFIG_MAP

    config = DATA_CONFIG_MAP["panda_omron"]
    metadata = checkpoint_metadata(checkpoint)

    class CheckpointNormalizedDataset(LeRobotSingleDataset):
        def _get_metadata(self, embodiment_tag: Any) -> Any:
            return metadata.model_copy(deep=True)

    return {
        task: CheckpointNormalizedDataset(
            dataset_path=root, modality_configs=config.modality_config(), transforms=config.transform(),
            embodiment_tag=EMBODIMENT, video_backend=video_backend,
        )
        for task, root in roots.items()
    }


class SubsetSamples(Dataset):
    """The subset's anchor chunks. ``labels`` rows carry ``task``, ``source_episode``, ``anchor_frame``, ``label``, ``weight``."""

    def __init__(self, datasets: Mapping[str, Any], samples: pd.DataFrame, conditioned: bool) -> None:
        self.datasets = dict(datasets)
        self.rows = list(zip(samples.task, samples.source_episode.astype(int), samples.anchor_frame.astype(int)))
        self.labels = samples.label.to_numpy(np.int64) if "label" in samples else np.zeros(len(samples), np.int64)
        self.weights = samples.weight.to_numpy(np.float32) if "weight" in samples else np.ones(len(samples), np.float32)
        self.conditioned = conditioned
        if conditioned and "label" not in samples:
            raise ValueError("Conditioned samples need a label column.")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Required by the official sampler; sampling here depends only on the sampler's seed and epoch."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        task, episode, frame = self.rows[index]
        dataset = self.datasets[task]
        raw = dataset.get_step_data(episode, frame)
        instruction = raw[LANGUAGE_KEY][0]
        item = dataset.transforms(raw)
        if self.conditioned:
            content = item["eagle_content"]
            prompts = [append_indicator(p, instruction, self.labels[index]) for p in content["text_list"]]
            item[CONDITIONED_KEY] = {**content, "text_list": prompts}
            item["advantage_label"] = np.asarray(self.labels[index], np.int64)
            item["chunk_weight"] = np.asarray(self.weights[index], np.float32)
        return item


class RecapCollator:
    """Official ``collate`` on the plain prompts and, when present, on the indicator prompts (keys ``cond_eagle_*``)."""

    def __init__(self, eagle_path: str | None = None) -> None:
        from gr00t.model.transforms import DEFAULT_EAGLE_PATH, build_eagle_processor

        self.processor = build_eagle_processor(eagle_path or DEFAULT_EAGLE_PATH)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        from gr00t.model.transforms import collate

        features = [dict(f) for f in features]
        conditioned = [f.pop(CONDITIONED_KEY) for f in features] if CONDITIONED_KEY in features[0] else None
        batch = collate(features, self.processor)
        if conditioned is not None:
            extra = collate([{"eagle_content": c} for c in conditioned], self.processor)
            batch.update({f"cond_{key}": value for key, value in extra.items()})
        return batch


def sample_rows(labels: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """The label table restricted to the given episode groups, in a fixed order."""
    chosen = labels[labels.group.isin(groups)]
    if chosen.empty:
        raise ValueError(f"No samples in groups {list(groups)}.")
    return chosen.sort_values(["task", "episode", "anchor_frame"], ignore_index=True)

