"""Evaluation of value critics: checkpoint loading, discrimination and advantage statistics, and ``badger evaluate value``.

The command evaluates a latent value critic checkpoint (weighted or not, with or without actions). It scores every anchor of the validation or test episodes, and a fixed random sample of training
anchors for the generalization gap, with the plain value cross-entropy and the expected-return error.
Nothing here uses supervision weights. Each metric is reported for all episodes, autonomous rollouts
only and human demonstrations only, per task, per anchor frame and per task and frame. Anchors are also
split into pre / transition / post-divergence phases of their task's onset (``phase_metrics.csv``: per
task, autonomous successes and failures separately, plus pooled and macro-averaged over tasks). The
phases are the ``supervision_weighting`` onsets of ``--phases-config`` whatever critic is scored, so a
critic trained without weighting (or with actions) is scored on the same phases; add ``--all-sources``
for critics trained with human demonstrations under the rollout-only data config. "Bin MAE" is
``expected_abs_bin_error``: mean |expected bin - target bin|.

    badger evaluate value         --config configs/experiments/critic/jepa_state_value_divergence_weighted.yaml         --checkpoint outputs/checkpoints/<run>/latent_critic/local/full_finetune/best --split valid"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from open_badger.config import load_training_config
from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    classes_to_returns,
    episode_sources,
    load_episode_records,
)
from open_badger.models.critics.weighting import PHASES, SupervisionWeighting
from open_badger.training.datasets import prepare_training_data
from open_badger.training.loop import build_model
from open_badger.training.run import build_parser


def load_critic(
    config: Path, data_config: Path | None, checkpoint: Path, metadata: Any
) -> tuple[torch.nn.Module, int]:
    """Build the critic a training config describes and load a checkpoint directory into it."""
    model_config, _ = load_training_config(config, data_config_path=data_config)
    model = build_model(model_config, dataset_metadata=metadata)
    info = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    tensors = load_file(str(checkpoint / info["artifact"]), device="cpu")
    model.load_training_checkpoint_artifact(info["artifact"], tensors)
    return model.eval(), int(info["step"])

def loader_options(data_config: Mapping[str, Any], batch_size: int | None, workers: int | None) -> dict[str, Any]:
    """Evaluation loader settings: the data config's loader, unshuffled, with optional batch size and workers."""
    loader = {**(data_config.get("loader", {}) or {}), "shuffle": False, "persistent_workers": False, "drop_last": False}
    if batch_size is not None:
        loader["batch_size"] = batch_size
    if workers is not None:
        loader["num_workers"] = workers
    return loader


def auroc(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """Probability a random positive outscores a random negative (ties count half); None if one class is missing."""
    scores = np.asarray(scores, dtype=np.float64)
    positives = np.asarray(positives, dtype=bool)
    count = int(positives.sum())
    if count == 0 or count == len(positives):
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start
        while stop + 1 < len(scores) and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    rank_sum = ranks[positives].sum()
    return float((rank_sum - count * (count + 1) / 2.0) / (count * (len(scores) - count)))


def advantage_summary(advantage: np.ndarray, near_zero: float) -> dict[str, float]:
    """Distribution of an advantage estimate; ``near_zero`` is the half-width of the "no signal" band."""
    advantage = np.asarray(advantage, dtype=np.float64)
    if advantage.size == 0:
        return {}
    quantiles = np.percentile(advantage, [5, 25, 50, 75, 95])
    return {
        "count": float(advantage.size),
        "mean": float(advantage.mean()),
        "std": float(advantage.std()),
        **{f"p{q:02d}": float(v) for q, v in zip((5, 25, 50, 75, 95), quantiles)},
        "positive_fraction": float((advantage > 0).mean()),
        "near_zero_fraction": float((np.abs(advantage) <= near_zero).mean()),
    }


def distribution(values: np.ndarray) -> dict[str, float]:
    """Mean and upper percentiles of a non-negative magnitude."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {"mean": float(values.mean()), "p50": float(p50), "p90": float(p90), "p99": float(p99)}


def grouped(values: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Select the same rows of every array."""
    return {name: array[mask] for name, array in values.items()}


METRICS = ("cross_entropy", "expected_return_mae", "normalized_return_mae", "support_normalized_return_mae",
           "accuracy", "expected_abs_bin_error", "mean_abs_bin_error", "pred_success_mass", "true_success_rate")

GAP_METRICS = ("cross_entropy", "expected_return_mae", "normalized_return_mae")

DEFAULT_PHASES_CONFIG = Path(__file__).resolve().parents[2] / "configs/experiments/critic/jepa_state_value_divergence_weighted.yaml"

SUBSETS = ("all", "autonomous", "human", "autonomous_success", "autonomous_failure")

@torch.no_grad()
def collect(model: torch.nn.Module, datasets: list[Any], loader: Mapping[str, Any], grid: torch.Tensor, failure_penalty: float) -> dict[str, np.ndarray]:
    """Per-anchor labels and unweighted losses and errors, in dataset order."""
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    bins = torch.arange(model.num_value_bins)
    success_classes = grid > -failure_penalty
    for dataset in datasets:
        batches = DataLoader(
            dataset, batch_size=int(loader.get("batch_size", 1)), shuffle=False, num_workers=int(loader.get("num_workers", 0)),
            pin_memory=bool(loader.get("pin_memory", False)) and torch.cuda.is_available(),
        )
        for batch in batches:
            outputs = model(model.preprocess_batch(batch))
            logits, probabilities = outputs["logits"].float(), outputs["probabilities"].float()
            device = logits.device
            target = torch.as_tensor(batch["return_class"], device=device).reshape(-1).long()
            truth = torch.as_tensor(batch["return"], device=device).float().reshape(-1)
            expected = (probabilities * grid.to(device)).sum(-1)
            values = {
                "cross_entropy": F.cross_entropy(logits, target, reduction="none"),
                "abs_return_error": (expected - truth).abs(),
                "accuracy": (probabilities.argmax(-1) == target).float(),
                "expected_abs_bin_error": ((probabilities * bins.to(device)).sum(-1) - target).abs(),
                "mean_abs_bin_error": (probabilities.argmax(-1) - target).abs().float(),
                "pred_success_mass": probabilities[:, success_classes.to(device)].sum(-1),
                "expected_return": expected, "return": truth,
                "episode": torch.as_tensor(batch["episode_index"]), "frame": torch.as_tensor(batch["frame_index"]),
                "task": torch.as_tensor(batch["task_id"]), "success": torch.as_tensor(batch["success"]),
                "length": torch.as_tensor(batch["episode_length"]),
            }
            for name, value in values.items():
                rows[name].append(value.detach().float().cpu().numpy())
    out = {name: np.concatenate(parts) for name, parts in rows.items()}
    for name in ("episode", "frame", "task", "length"):
        out[name] = out[name].astype(np.int64)
    out["success"] = out["success"].astype(bool)
    return out

def summarize(P: Mapping[str, np.ndarray], mask: np.ndarray, support: float) -> dict[str, float] | None:
    """Unweighted value metrics over the anchors in ``mask``, or ``None`` when it is empty."""
    n = int(mask.sum())
    if n == 0:
        return None
    mae = float(P["abs_return_error"][mask].mean())
    return {
        "anchors": n, "episodes": int(len(np.unique(P["episode"][mask]))),
        "cross_entropy": float(P["cross_entropy"][mask].mean()), "expected_return_mae": mae,
        "normalized_return_mae": mae / max(float(np.abs(P["return"][mask]).mean()), 1e-6),
        "support_normalized_return_mae": mae / support, "accuracy": float(P["accuracy"][mask].mean()),
        "expected_abs_bin_error": float(P["expected_abs_bin_error"][mask].mean()),
        "mean_abs_bin_error": float(P["mean_abs_bin_error"][mask].mean()),
        "pred_success_mass": float(P["pred_success_mass"][mask].mean()), "true_success_rate": float(P["success"][mask].mean()),
    }

def subset_masks(P: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Anchor masks of every subset: all, autonomous, human, autonomous success and autonomous failure."""
    auto = P["autonomous"]
    return {"all": np.ones(len(auto), bool), "autonomous": auto, "human": ~auto,
            "autonomous_success": auto & P["success"], "autonomous_failure": auto & ~P["success"]}

def tables(P: Mapping[str, np.ndarray], tasks: list[str], support: float, split: str) -> dict[str, list[dict[str, Any]]]:
    """Overall, per-task, per-timestep and per-task-timestep metric rows of every subset."""
    masks = subset_masks(P)
    out: dict[str, list[dict[str, Any]]] = {"overall": [], "per_task": [], "per_timestep": [], "per_task_timestep": []}
    for subset, mask in masks.items():
        row = summarize(P, mask, support)
        if row:
            out["overall"].append({"split": split, "subset": subset, **row})
    for subset in ("all", "autonomous", "human"):
        for task_id, name in enumerate(tasks):
            row = summarize(P, masks[subset] & (P["task"] == task_id), support)
            if row:
                out["per_task"].append({"split": split, "subset": subset, "task": name, **row})
        for frame in np.unique(P["frame"][masks[subset]]):
            at = masks[subset] & (P["frame"] == frame)
            out["per_timestep"].append({"split": split, "subset": subset, "frame": int(frame), **summarize(P, at, support)})
            for task_id, name in enumerate(tasks):
                row = summarize(P, at & (P["task"] == task_id), support)
                if row:
                    out["per_task_timestep"].append({"split": split, "subset": subset, "task": name, "frame": int(frame), **row})
    return out

def phase_tables(P: Mapping[str, np.ndarray], tasks: list[str], support: float, split: str) -> list[dict[str, Any]]:
    """Autonomous anchors by phase (pre / transition / post) and outcome: per task, pooled and macro-averaged over tasks.

    Tasks without an onset have no phase and are left out.
    """
    outcomes = {"success": P["success"], "failure": ~P["success"], "all": np.ones(len(P["success"]), bool)}
    base = P["autonomous"]
    rows: list[dict[str, Any]] = []
    per_task: dict[tuple[str, str, str], dict[str, float]] = {}
    for outcome, omask in outcomes.items():
        for index, phase in enumerate(PHASES):
            at = base & omask & (P["phase"] == index)
            pooled = summarize(P, at, support)
            if pooled:
                rows.append({"split": split, "level": "pooled", "task": "all_weighted_tasks", "phase": phase, "outcome": outcome, **pooled})
            for task_id, name in enumerate(tasks):
                row = summarize(P, at & (P["task"] == task_id), support)
                if row:
                    rows.append({"split": split, "level": "task", "task": name, "phase": phase, "outcome": outcome, **row})
                    per_task[(outcome, phase, name)] = row
            members = [r for (o, p, _), r in per_task.items() if (o, p) == (outcome, phase)]
            if members:
                rows.append({"split": split, "level": "macro", "task": "mean_over_tasks", "phase": phase, "outcome": outcome,
                             "anchors": sum(r["anchors"] for r in members), "episodes": sum(r["episodes"] for r in members),
                             **{m: float(np.mean([r[m] for r in members])) for m in METRICS}})
    return rows

def generalization_gap(held: Mapping[str, list[dict[str, Any]]], train: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Held-out minus training metric for the pooled subsets and for every task."""
    rows = []
    for key, labels in (("overall", ("subset",)), ("per_task", ("subset", "task"))):
        reference = {tuple(r[l] for l in labels): r for r in train[key]}
        for r in held[key]:
            match = reference.get(tuple(r[l] for l in labels))
            if match is not None:
                rows.append({**{l: r[l] for l in labels}, "level": key, "held_out_anchors": r["anchors"], "train_anchors": match["anchors"],
                             **{f"{m}_held_out": r[m] for m in GAP_METRICS}, **{f"{m}_train": match[m] for m in GAP_METRICS},
                             **{f"{m}_gap": r[m] - match[m] for m in GAP_METRICS}})
    return rows

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parser of ``badger evaluate value``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Training config of the critic.")
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="A checkpoint directory (best, final or a step).")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--train-anchors", type=int, default=20000,
                        help="Training anchors scored for the generalization gap (random, fixed seed); 0 scores all, -1 none.")
    parser.add_argument("--phases-config", type=Path, default=DEFAULT_PHASES_CONFIG,
                        help="Job whose supervision_weighting onsets define the pre / transition / post phases.")
    parser.add_argument("--all-sources", action="store_true", help="Ignore data.source_filter (critics trained with human demonstrations).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--output-dir", type=Path, help="Default: <checkpoint>/evaluation-<split>.")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    """Evaluate a value critic checkpoint unweighted on a split and write its report."""
    args = parse_args(argv)
    options = ["--config", str(args.config)] + (["--data-config", str(args.data_config)] if args.data_config else [])
    options += ["--all-sources"] if args.all_sources else []
    model_config, data_config, train_set, metadata, groups = prepare_training_data(build_parser().parse_args(options), held_out=args.split)
    model, step = load_critic(args.config, args.data_config, args.checkpoint, metadata)
    loader = loader_options(data_config, args.batch_size, args.num_workers)
    source = data_config["source"]
    records = load_episode_records(source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH)
    config = train_set.config
    grid = classes_to_returns(torch.arange(model.num_value_bins), config)
    support = -config.min_return
    tasks = list(model.task_names)
    phase_model_config, _ = load_training_config(args.phases_config)
    phaser = SupervisionWeighting.from_config(phase_model_config.get("supervision_weighting"), tasks)
    if phaser is None or not phaser.onsets:
        raise ValueError(f"{args.phases_config} has no onset_ramp supervision_weighting to define the phases.")

    def predictions(datasets: list[Any]) -> dict[str, np.ndarray]:
        P = collect(model, datasets, loader, grid, config.failure_penalty)
        sources = episode_sources(records, P["episode"].tolist())
        P["autonomous"] = np.array([sources[int(e)] == "rollout" for e in P["episode"]])
        P["phase"] = phaser.phases(torch.as_tensor(P["task"]), torch.as_tensor(P["frame"])).numpy()
        return P

    held_P = predictions(list(groups.values()))
    held = tables(held_P, tasks, support, args.split)
    report: dict[str, Any] = {"checkpoint": str(args.checkpoint), "step": step, "split": args.split, "unweighted": True,
                              "anchors": int(len(held_P["frame"])), "overall": held["overall"]}
    held_phases = phase_tables(held_P, tasks, support, args.split)
    outputs = {"overall": held["overall"], "per_task": held["per_task"], "per_timestep": held["per_timestep"],
               "per_task_timestep": held["per_task_timestep"], "phase_metrics": held_phases}
    report["autonomous_phases"] = [r for r in held_phases if r["level"] != "task"]
    train_P = None
    if args.train_anchors >= 0:
        indices = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(args.seed))
        if args.train_anchors:
            indices = indices[: args.train_anchors]
        train_P = predictions([Subset(train_set, sorted(indices.tolist()))])
        train = tables(train_P, tasks, support, "train")
        gap = generalization_gap(held, train)
        report["train_anchors"] = int(len(train_P["frame"]))
        report["generalization_gap"] = [r for r in gap if r["level"] == "overall"]
        outputs["generalization_gap"] = gap
        for key in ("overall", "per_task", "per_timestep", "per_task_timestep"):
            outputs[key] = outputs[key] + train[key]
        outputs["phase_metrics"] = held_phases + phase_tables(train_P, tasks, support, "train")
    directory = args.output_dir or args.checkpoint / f"evaluation-{args.split}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(directory / f"{name}.csv", index=False)
    np.savez_compressed(directory / "predictions_held_out.npz", **held_P)
    if train_P is not None:
        np.savez_compressed(directory / "predictions_train.npz", **train_P)
    (directory / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{args.split}: {report['anchors']} anchors at update {step}; written to {directory}")
    for row in held["overall"]:
        print(f"  {row['subset']:<20} n={row['anchors']:>6}  CE {row['cross_entropy']:.4f}  return MAE {row['expected_return_mae']:.2f}")
    for row in held_phases:
        if row["level"] == "pooled" and row["outcome"] == "all":
            print(f"  autonomous {row['phase']:<10} n={row['anchors']:>6}  bin MAE {row['expected_abs_bin_error']:.3f}  CE {row['cross_entropy']:.4f}")
    for row in report.get("generalization_gap", []):
        print(f"  gap {row['subset']:<16} CE {row['cross_entropy_gap']:+.4f}  return MAE {row['expected_return_mae_gap']:+.2f}")
