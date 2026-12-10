"""Measure how much a factorized critic's outputs move when only the action chunk changes.

Holds the visual latents, robot state history and task fixed and replaces the actions with
shuffled chunks from other episodes of the same task, zeros, or the recorded actions plus noise.
Reports the change in expected duration, failure probability, reconstructed return and predicted
future latents. A large change shows the critic reads its actions; it does not show the actions
are used correctly, and a small one means they are ignored.

    python scripts/evaluate_action_sensitivity.py         --config configs/training/critics/latent/factorized.yaml         --checkpoint outputs/checkpoints/<run>/<model>/<dataset>/full_finetune/best --split test"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_badger.data.returns import ground_truth_return
from open_badger.evaluation.factorized import flatten
from open_badger.evaluation.loading import (
    build_action_pool,
    iterate_batches,
    load_evaluation,
    swapped,
)
from open_badger.evaluation.metrics import distribution
from open_badger.logging import ExperimentLogger

QUANTITIES = ("expected_duration", "failure_probability", "reconstructed_return", "future_latents")

def perturbed(batch: Mapping[str, Any], model: Any, kind: str, scale: float, generator: torch.Generator) -> dict[str, Any]:
    """The batch with its raw actions zeroed or noised in proportion to each dimension's q01 to q99 range."""
    action = torch.as_tensor(batch["action"]).float()
    if kind == "zeroed":
        return {**batch, "action": torch.zeros_like(action)}
    span = (model.action_q99 - model.action_q01).cpu()
    noise = torch.randn(action.shape, generator=generator) * span * scale
    return {**batch, "action": action + noise}

@torch.no_grad()
def measure(
    model: Any, groups: Mapping[str, Any], loader: Mapping[str, Any], *, penalty: float, scale: float, seed: int
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Per-anchor absolute and signed changes by variant, plus the base predictions and labels."""
    pool = build_action_pool(groups, seed)
    generator = torch.Generator().manual_seed(seed)
    change: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    base: dict[str, list[np.ndarray]] = defaultdict(list)

    def summarize(outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        summary = {
            "expected_duration": model.expected_duration(outputs),
            "failure_probability": outputs["failure_probability"].float(),
            "reconstructed_return": model.reconstructed_return(outputs, penalty),
        }
        if "predicted_future" in outputs:
            summary["future_latents"] = outputs["predicted_future"].float().flatten(1)
        return summary

    def keep(store: dict[str, list[np.ndarray]], name: str, values: torch.Tensor) -> None:
        store[name].append(values.detach().float().cpu().numpy())

    for batch in iterate_batches(groups, loader):
        reference = summarize(model(model.preprocess_batch(batch)))
        keep(base, "task", torch.as_tensor(batch["task_id"]))
        truth = ground_truth_return(batch["steps_remaining"], batch["success"], penalty, model.duration_config.step_penalty)
        keep(base, "truth", truth)
        for name, values in reference.items():
            keep(base, name, values.abs().mean(dim=1) if values.ndim > 1 else values)
        variants = {
            "shuffled": swapped(batch, pool),
            "zeroed": perturbed(batch, model, "zeroed", scale, generator),
            "noised": perturbed(batch, model, "noised", scale, generator),
        }
        for kind, variant in variants.items():
            outputs = model(model.preprocess_batch(variant))
            moved = summarize(outputs)
            keep(change[kind], "return_error", (moved["reconstructed_return"].cpu() - truth).abs())
            for name in QUANTITIES:
                if name in moved:
                    delta = moved[name] - reference[name]
                    keep(change[kind], f"{name}/signed", delta.mean(dim=1) if delta.ndim > 1 else delta)
                    keep(change[kind], f"{name}/abs", delta.abs().mean(dim=1) if delta.ndim > 1 else delta.abs())
        keep(change["original"], "return_error", (reference["reconstructed_return"].cpu() - truth).abs())
    join = lambda parts: {name: np.concatenate(values) for name, values in parts.items()}
    return {kind: join(parts) for kind, parts in change.items()}, join(base)

def report_for(
    change: Mapping[str, Mapping[str, np.ndarray]], base: Mapping[str, np.ndarray], tasks: list[str]
) -> dict[str, Any]:
    """Return error and change of each output under each action swap, against the spread of the unswapped outputs."""
    report: dict[str, Any] = {"reference": {
        f"{name}_std": float(base[name].std()) for name in QUANTITIES[:3]
    }}
    if "future_latents" in base:
        report["reference"]["future_latents_mean_abs"] = float(base["future_latents"].mean())
    for kind, values in change.items():
        entry: dict[str, Any] = {"return_mae": float(values["return_error"].mean())}
        for name in QUANTITIES:
            if f"{name}/abs" not in values:
                continue
            magnitude, signed = values[f"{name}/abs"], values[f"{name}/signed"]
            entry[name] = {
                "abs": distribution(magnitude),
                "signed_mean": float(signed.mean()),
                "per_task": {
                    task: distribution(magnitude[base["task"] == i])
                    for i, task in enumerate(tasks) if (base["task"] == i).any()
                },
            }
        report[kind] = entry
    return report

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parser of ``scripts/evaluate_action_sensitivity.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--failure-penalty", type=float, default=1200.0, help="Penalty for the reconstructed return.")
    parser.add_argument("--noise-scale", type=float, default=0.05,
                        help="Noise standard deviation as a fraction of each action dimension's q01 to q99 range.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--wandb-group")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    """Measure how the critic's outputs change when only the actions change, and write the JSON report."""
    args = parse_args(argv)
    model, step, model_config, _, loader, groups, _ = load_evaluation(
        args.config, args.data_config, args.checkpoint, args.split, args.batch_size, args.num_workers
    )
    if not model.use_actions:
        raise ValueError("This critic was trained without action inputs; there is nothing to vary.")
    change, base = measure(
        model, groups, loader, penalty=args.failure_penalty, scale=args.noise_scale, seed=args.seed
    )
    report = report_for(change, base, list(model.task_names))
    report.update(checkpoint=str(args.checkpoint), step=step, split=args.split, noise_scale=args.noise_scale,
                  failure_penalty=args.failure_penalty, anchors=len(base["task"]))
    output = args.output or args.checkpoint / f"action-sensitivity-{args.split}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{args.split}: {report['anchors']} anchors at update {step}; report written to {output}")
    for kind in ("shuffled", "zeroed", "noised"):
        moves = ", ".join(
            f"{name} {report[kind][name]['abs']['mean']:.4g}" for name in QUANTITIES if name in report[kind]
        )
        print(f"  {kind}: mean |change| {moves}; return MAE {report[kind]['return_mae']:.2f}")
    print(f"  original return MAE {report['original']['return_mae']:.2f}")
    if args.wandb:
        logger = ExperimentLogger(
            {"console": False, "wandb": {
                "enabled": True, "project": args.wandb_project, "entity": args.wandb_entity,
                "run_name": args.wandb_run_name, "run_id": args.wandb_run_id, "group": args.wandb_group,
                "job_type": "action-sensitivity",
            }},
            {"model": model_config, "evaluation": {k: str(v) for k, v in vars(args).items()}},
            repository_root=Path(__file__).resolve().parents[1],
            default_run_name=f"action-sensitivity-{args.split}-{step}",
        )
        logger.log_metrics(flatten("action_sensitivity", {k: v for k, v in report.items() if isinstance(v, dict)}, {}), step=step)
        logger.close()
