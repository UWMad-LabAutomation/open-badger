"""Training and held-out datasets of a job: episode selection, splits, return labels and the latent cache."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset, Subset

from open_badger.config import load_training_config
from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    AnchorFrameDataset,
    DatasetMetadata,
    LatentCache,
    LatentWindowDataset,
    ReturnConfig,
    ReturnLabeledDataset,
    effective_episode_lengths,
    episode_sources,
    excluded_episodes,
    load_episode_records,
    observation_history_stride,
    open_lerobot_dataset,
    read_frame_columns,
    selected_episode_lengths,
    split_validation_episodes,
)
from open_badger.training.loop import seed_training


def apply_gradient_checkpointing_override(
    model_config: dict[str, Any],
    enabled: bool | None,
) -> None:
    """Set ``gradient_checkpointing`` of the selected strategy from the CLI flag, when given."""
    if enabled is None:
        return
    finetuning = dict(model_config.get("finetuning", {}) or {})
    strategy = str(finetuning.get("selected_strategy", "lora"))
    strategies = dict(finetuning.get("strategies", {}) or {})
    strategy_config = dict(strategies[strategy])
    strategy_config["gradient_checkpointing"] = enabled
    strategies[strategy] = strategy_config
    finetuning["strategies"] = strategies
    model_config["finetuning"] = finetuning

def prepare_training_data(
    args: argparse.Namespace, held_out: str = "valid"
) -> tuple[dict[str, Any], dict[str, Any], Dataset, DatasetMetadata, dict[str, Dataset]]:
    """Datasets for a run; ``held_out="test"`` returns the fixed test episodes as the held-out groups."""
    if held_out not in ("valid", "test"):
        raise ValueError("held_out must be 'valid' or 'test'.")
    model_config, data_config = load_training_config(
        args.config, strategy=args.strategy, data_config_path=args.data_config
    )
    apply_gradient_checkpointing_override(model_config, args.gradient_checkpointing)
    model_training = model_config.get("training", {}) or {}
    seed = model_training.get("seed")
    if seed is not None:
        seed_training(int(seed))
    finetuning_config = dict(model_config.get("finetuning", {}) or {})
    if args.action_expert_only is not None:
        finetuning_config["action_expert_only"] = args.action_expert_only
    model_config["finetuning"] = finetuning_config
    source = dict(data_config.get("source", {}) or {})
    if args.dataset_id is not None:
        source["dataset_id"] = args.dataset_id
    if args.revision is not None:
        source["revision"] = args.revision
    if args.backend is not None:
        source["backend"] = args.backend
    if args.data_root is not None:
        source["root"] = str(args.data_root)
    if args.episodes is not None:
        source["episodes"] = args.episodes
    if args.outcomes_path is not None:
        source["outcomes_path"] = str(args.outcomes_path)
    data_config["source"] = source
    if args.all_sources:
        data_config["source_filter"] = None
    if args.image_keys is not None:
        data_config.setdefault("features", {})["image_keys"] = args.image_keys
    if args.normalize_gripper is not None:
        embodiment_config = dict(data_config.get("embodiment", {}) or {})
        embodiment_config["normalize_gripper"] = args.normalize_gripper
        data_config["embodiment"] = embodiment_config

    full = open_lerobot_dataset(data_config)
    if len(full) == 0:
        raise ValueError("The selected dataset episodes contain no frames.")
    value_config = model_config.get("value")
    outcomes = return_config = records = terminal_frames = None
    if value_config:
        # Value critics train on per-frame return classes derived from episode outcomes.
        outcomes_path = source.get("outcomes_path") or Path(full.root) / OUTCOMES_RELATIVE_PATH
        records = load_episode_records(outcomes_path)
        outcomes = {episode: bool(record["success"]) for episode, record in records.items()}
        terminal_frames = {
            episode: record.get("first_success_frame") for episode, record in records.items()
        }
        labeled = effective_episode_lengths(
            selected_episode_lengths(full), outcomes, terminal_frames
        )
        # Resolved once from every candidate episode so train and validation share a bin grid.
        return_config = ReturnConfig.from_mapping(
            value_config, longest_episode=max(labeled.values())
        )
    candidates = sorted(full.episodes if full.episodes is not None else range(full.meta.total_episodes))
    test_episodes = set(held_out_test_episodes(data_config))
    source_filter = data_config.get("source_filter")
    excluded: set[int] = set()
    if source_filter:
        if records is None:
            raise ValueError("data.source_filter needs episode outcomes (value critics).")
        excluded = excluded_episodes(records, source_filter, [*candidates, *test_episodes])
        candidates = [e for e in candidates if e not in excluded]
        test_episodes -= excluded
        labeled = {e: n for e, n in labeled.items() if e not in excluded}
        return_config = ReturnConfig.from_mapping(
            value_config, longest_episode=max(labeled.values())
        )
    all_candidates = candidates
    candidates = [e for e in candidates if e not in test_episodes]
    if held_out == "test":
        if not test_episodes:
            raise ValueError("data.split.path lists no test episodes.")
        test_validation = {**(data_config.get("validation") or {}), "episodes": sorted(test_episodes)}
        validation_episodes = split_validation(
            {**data_config, "validation": test_validation}, all_candidates, outcomes, records
        )
    else:
        validation_episodes = split_validation(data_config, candidates, outcomes, records)
    latent_settings = latent_options(data_config, model_config, full) if data_config.get("latents") else None
    anchor_settings = anchor_options(data_config, model_config) if data_config.get("anchors") else None
    if latent_settings is not None and anchor_settings is not None:
        raise ValueError("data.latents and data.anchors are alternatives: set one.")

    def wrap(dataset: Any) -> Dataset:
        if not value_config:
            return dataset
        if latent_settings is not None:
            return LatentWindowDataset(
                dataset, outcomes, value_config, config=return_config,
                terminal_frames=terminal_frames, records=records, **latent_settings,
            )
        if anchor_settings is not None:
            return AnchorFrameDataset(
                dataset, outcomes, value_config, config=return_config,
                terminal_frames=terminal_frames, records=records, **anchor_settings,
            )
        return ReturnLabeledDataset(
            dataset, outcomes, value_config, config=return_config, terminal_frames=terminal_frames
        )

    train_raw = full
    validation_sets: dict[str, Dataset] = {}
    if validation_episodes or test_episodes or excluded:
        held_out = {e for episodes in validation_episodes.values() for e in episodes}
        data_config["source"]["episodes"] = [e for e in candidates if e not in held_out]
        train_raw = open_lerobot_dataset(data_config)
    if validation_episodes:
        data_config["validation"] = {
            **(data_config.get("validation") or {}),
            "resolved_episodes": validation_episodes,
        }
        if data_config["validation"].get("group_by") == "task_source":
            pools = {
                pool: [name for name in validation_episodes if name.split("/")[1] == source]
                for pool, source in (("autonomous", "rollout"), ("human", "human"))
            }
            data_config["validation"]["pools"] = {pool: names for pool, names in pools.items() if names}
        stride = max(1, int((data_config["validation"] or {}).get("frame_stride", 1)))
        for group, episodes in validation_episodes.items():
            group_dataset = wrap(open_lerobot_dataset(data_config, episodes=episodes))
            validation_sets[group] = Subset(group_dataset, range(0, len(group_dataset), stride))
    metadata = DatasetMetadata.from_lerobot(train_raw)
    model_config["data"] = data_config
    return model_config, data_config, wrap(train_raw), metadata, validation_sets

def held_out_test_episodes(data_config: Mapping[str, Any]) -> list[int]:
    """Episodes of ``data.split.path`` (badger critic-split) kept out of training."""
    path = (data_config.get("split") or {}).get("path")
    if not path:
        return []
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found; create it with badger critic-split.")
    return [int(e) for e in json.loads(Path(path).read_text(encoding="utf-8"))["test_episodes"]]

def latent_options(
    data_config: Mapping[str, Any], model_config: Mapping[str, Any], dataset: Any
) -> dict[str, Any]:
    """Keyword arguments for ``LatentWindowDataset``, shared by the train and validation sets."""
    sampling = data_config.get("sampling", {}) or {}
    latents = data_config["latents"]
    options = {
        "history_steps": int(sampling.get("observation_history_steps", 1)),
        "history_stride": observation_history_stride(sampling, fps=float(dataset.meta.fps)),
        "horizon": int(sampling.get("action_horizon", 0)),
        "anchor_stride": int(latents["anchor_stride"]),
    }
    cache = LatentCache(latents["cache_dir"])
    cache.check({**options, "camera_keys": list(data_config["features"]["image_keys"])})
    settings = model_config.get("latent", {}) or {}
    return {
        **options,
        "cache": cache,
        "columns": read_frame_columns(dataset.root, ("observation.state", "action")),
        "task_names": list((model_config.get("input", {}) or {}).get("task_names") or []),
        "load_future": float(settings.get("loss_weight", 0.0)) > 0,
    }

def anchor_options(data_config: Mapping[str, Any], model_config: Mapping[str, Any]) -> dict[str, Any]:
    """Keyword arguments for ``AnchorFrameDataset``, shared by the train and validation sets."""
    return {
        "anchor_stride": int(data_config["anchors"]["stride"]),
        "task_names": list((model_config.get("input", {}) or {}).get("task_names") or []),
    }

def split_validation(
    data_config: Mapping[str, Any],
    candidates: list[int],
    outcomes: Mapping[int, bool] | None,
    records: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, list[int]]:
    """Resolve held-out validation episodes into named groups (empty when disabled).

    ``validation.episodes`` lists them explicitly, and ``validation.split`` selects the episodes
    whose outcomes record has that ``split`` value; otherwise ``num_success`` and
    ``num_failure`` are drawn with ``seed``, stratified by episode outcome. ``group_by: task``
    names the groups ``<task>/<outcome>``; ``task_source`` names them ``<task>/<source>/<outcome>``.
    """
    validation = data_config.get("validation") or {}
    explicit = validation.get("episodes")
    split_name = validation.get("split")
    if split_name and not explicit:
        if records is None:
            raise ValueError("validation.split needs episode outcomes with a split field.")
        explicit = [e for e in candidates if records.get(e, {}).get("split") == split_name]
        if not explicit:
            raise ValueError(f"No episodes have split {split_name!r} in the outcomes file.")
    num_success = int(validation.get("num_success", 0))
    num_failure = int(validation.get("num_failure", 0))
    if explicit:
        episodes = sorted({int(e) for e in explicit})
        unknown = sorted(set(episodes) - set(candidates))
        if unknown:
            raise ValueError(f"validation.episodes are not selected training candidates: {unknown}.")
        if outcomes is None:
            groups = {"all": episodes}
        else:
            groups = {
                "success": [e for e in episodes if outcomes[e]],
                "failure": [e for e in episodes if not outcomes[e]],
            }
    elif num_success or num_failure:
        if outcomes is None:
            raise ValueError(
                "validation.num_success/num_failure need episode outcomes (value critics); "
                "list validation.episodes explicitly otherwise."
            )
        _, held_success, held_failure = split_validation_episodes(
            outcomes, candidates, num_success=num_success, num_failure=num_failure,
            seed=int(validation.get("seed", 0)),
        )
        groups = {"success": held_success, "failure": held_failure}
    else:
        return {}
    group_by = validation.get("group_by")
    if group_by in ("task", "task_source"):
        if records is None:
            raise ValueError(f"validation.group_by: {group_by} needs episode outcome records.")
        sources = episode_sources(records, [e for eps in groups.values() for e in eps]) if group_by == "task_source" else {}
        by_task: dict[str, list[int]] = {}
        for name, eps in groups.items():
            for e in eps:
                parts = [str(records[e].get("task")), *([sources[e]] if sources else []), name]
                by_task.setdefault("/".join(parts), []).append(e)
        groups = by_task
    groups = {name: eps for name, eps in groups.items() if eps}
    if sum(len(eps) for eps in groups.values()) >= len(candidates):
        raise ValueError("The validation split leaves no training episodes.")
    return groups

def apply_loader_overrides(args: argparse.Namespace, data_config: dict[str, Any]) -> None:
    """Apply ``--batch-size`` and ``--num-workers`` to the data config's loader settings."""
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive.")
        data_config.setdefault("loader", {})["batch_size"] = args.batch_size
    elif args.vla_smoke_test or args.vla_inference_smoke_test:
        data_config.setdefault("loader", {})["batch_size"] = 1
    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError("--num-workers must be non-negative.")
        loader_config = data_config.setdefault("loader", {})
        loader_config["num_workers"] = args.num_workers
        if args.num_workers == 0:
            loader_config["persistent_workers"] = False

def selected_episodes(data_config: Mapping[str, Any]) -> list[int] | None:
    """Sorted episode ids of ``data.source.episodes``, or ``None`` for every episode."""
    episodes = (data_config.get("source", {}) or {}).get("episodes")
    return None if episodes is None else sorted({int(episode) for episode in episodes})
