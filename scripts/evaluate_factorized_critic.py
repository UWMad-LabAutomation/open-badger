"""Evaluate a factorized critic checkpoint on the validation or test episodes.

Reports the duration head, the failure head, the return reconstructed for a sweep of failure
penalties against the ground truth recomputed for each penalty, the future-latent loss, and offline
advantage estimates. Does not choose a failure penalty: return error falls mechanically as the
penalty shrinks, so the choice rests on downstream policy improvement.

    python scripts/evaluate_factorized_critic.py \
        --config configs/training/train_vjepa_factorized_critic.yaml \
        --checkpoint outputs/checkpoints/<run>/<model>/<dataset>/full_finetune/best --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from open_badger.data.returns import ground_truth_return, reconstruct_return
from open_badger.logging import ExperimentLogger
from open_badger.training.critic_evaluation import (
    ActionPool,
    advantage_summary,
    auroc,
    monte_carlo_advantage,
    n_step_advantage,
)
from open_badger.training.datasets import prepare_training_data
from open_badger.training.loop import build_model
from open_badger.config import load_training_config
from open_badger.training.run import build_parser

DEFAULT_PENALTIES = (0, 300, 600, 900, 1200, 1800, 2400)
STAGES = 5


def load_critic(
    config: Path, data_config: Path | None, checkpoint: Path, metadata: Any, native_metadata: Any
) -> tuple[torch.nn.Module, int]:
    """Build the critic a training config describes and load a checkpoint directory into it."""
    model_config, _ = load_training_config(config, data_config_path=data_config)
    model = build_model(model_config, dataset_metadata=metadata, native_metadata=native_metadata)
    info = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    tensors = load_file(str(checkpoint / info["artifact"]), device="cpu")
    model.load_training_checkpoint_artifact(info["artifact"], tensors)
    return model.eval(), int(info["step"])


def load_evaluation(
    config: Path, data_config: Path | None, checkpoint: Path, split: str, batch_size: int | None, workers: int | None
) -> tuple[torch.nn.Module, int, dict[str, Any], dict[str, Any], dict[str, Any], Mapping[str, Any], tuple[Any, Any]]:
    """``(model, step, model_config, data_config, loader_config, groups, (metadata, native_metadata))``."""
    options = ["--config", str(config)] + (["--data-config", str(data_config)] if data_config else [])
    args = build_parser().parse_args(options)
    model_config, data_config_loaded, train_set, metadata, groups = prepare_training_data(args, held_out=split)
    model, step = load_critic(config, data_config, checkpoint, metadata, train_set.meta)
    if not hasattr(model, "reconstructed_return"):
        raise ValueError("The evaluation scripts need a factorized critic (vjepa_factorized_critic).")
    loader = dict(data_config_loaded.get("loader", {}) or {})
    loader.update(shuffle=False, persistent_workers=False, drop_last=False)
    if batch_size is not None:
        loader["batch_size"] = batch_size
    if workers is not None:
        loader["num_workers"] = workers
        loader["persistent_workers"] = False
    return model, step, model_config, data_config_loaded, loader, groups, (metadata, train_set.meta)


def iterate_batches(groups: Mapping[str, Any], loader: Mapping[str, Any]):
    """Every held-out anchor once, in a fixed order, group by group."""
    for dataset in groups.values():
        yield from DataLoader(
            dataset,
            batch_size=int(loader.get("batch_size", 1)),
            shuffle=False,
            num_workers=int(loader.get("num_workers", 0)),
            pin_memory=bool(loader.get("pin_memory", False)) and torch.cuda.is_available(),
        )


def build_action_pool(groups: Mapping[str, Any], seed: int) -> ActionPool:
    """Action chunks of every held-out anchor, read without touching the latent cache."""
    actions, pads, tasks, episodes = [], [], [], []
    for subset in groups.values():
        for index in subset.indices:
            action, pad, task, episode = subset.dataset.action_chunk(index)
            actions.append(action), pads.append(pad), tasks.append(task), episodes.append(episode)
    return ActionPool(
        torch.stack(actions), torch.stack(pads), torch.tensor(tasks), torch.tensor(episodes), seed=seed
    )


def swapped(batch: Mapping[str, Any], pool: ActionPool) -> dict[str, Any]:
    """The batch with each anchor's actions replaced by another episode's of the same task."""
    action, pad = pool.sample(batch["task_id"], batch["episode_index"])
    return {**batch, "action": action, "action_is_pad": pad}


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    groups: Mapping[str, Any],
    loader: Mapping[str, Any],
    *,
    state_model: torch.nn.Module | None,
    marginal_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Per-anchor labels and predictions; optionally a state-value estimate for the advantages."""
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    pool = build_action_pool(groups, seed) if marginal_samples else None

    def add(name: str, values: torch.Tensor) -> None:
        rows[name].append(values.detach().float().cpu().numpy())

    for batch in iterate_batches(groups, loader):
        inputs = model.preprocess_batch(batch)
        outputs = model(inputs)
        device = outputs["logits"].device
        targets = model._duration_targets(batch, device)
        probabilities = outputs["probabilities"].float()
        bins = torch.arange(model.num_value_bins, device=device)
        for name, key in (("episode", "episode_index"), ("frame", "frame_index"), ("length", "episode_length"),
                          ("success", "success"), ("steps", "steps_remaining"), ("task", "task_id")):
            add(name, torch.as_tensor(batch[key]))
        add("dur_return", model.duration_return(outputs))
        add("failure_logit", outputs["failure_logit"])
        add("p_fail", outputs["failure_probability"])
        add("nll", F.cross_entropy(outputs["logits"].float(), targets, reduction="none"))
        add("target_bin", targets)
        add("expected_bin", (probabilities * bins).sum(dim=-1))
        add("argmax_bin", probabilities.argmax(dim=-1))
        if "predicted_future" in outputs:
            future = inputs["future_latents"]
            add("future_l1", (outputs["predicted_future"].float() - future.float()).abs().mean(dim=(1, 2, 3)))
            add("future_valid", inputs["future_valid"])
        if state_model is not None:
            state_outputs = state_model(state_model.preprocess_batch(batch))
            add("v_dur_return", state_model.duration_return(state_outputs))
            add("v_p_fail", state_outputs["failure_probability"])
        if pool is not None:
            draws = [model(model.preprocess_batch(swapped(batch, pool))) for _ in range(marginal_samples)]
            add("m_dur_return", torch.stack([model.duration_return(d) for d in draws]).mean(0))
            add("m_p_fail", torch.stack([d["failure_probability"].float() for d in draws]).mean(0))
    predictions = {name: np.concatenate(parts) for name, parts in rows.items()}
    for name in ("episode", "frame", "length", "task"):
        predictions[name] = predictions[name].astype(np.int64)
    predictions["success"] = predictions["success"].astype(bool)
    if "future_valid" in predictions:
        predictions["future_valid"] = predictions["future_valid"].astype(bool)
    return predictions


def _mean_by(values: np.ndarray, labels: np.ndarray, names: list[str]) -> dict[str, float]:
    return {name: float(values[labels == i].mean()) for i, name in enumerate(names) if (labels == i).any()}


def duration_report(P: Mapping[str, np.ndarray], model: Any, tasks: list[str]) -> dict[str, Any]:
    error = np.abs(-P["dur_return"] / model.duration_config.step_penalty - P["steps"])
    return {
        "cross_entropy": float(P["nll"].mean()),
        "expected_duration_mae": float(error.mean()),
        "accuracy": float((P["argmax_bin"] == P["target_bin"]).mean()),
        "expected_bucket_error": float(np.abs(P["expected_bin"] - P["target_bin"]).mean()),
        "per_task_expected_duration_mae": _mean_by(error, P["task"], tasks),
    }


def outcome_report(P: Mapping[str, np.ndarray], tasks: list[str]) -> dict[str, Any]:
    failed = ~P["success"]
    logit = P["failure_logit"].astype(np.float64)
    bce = np.logaddexp(0.0, logit) - failed * logit
    p = P["p_fail"].astype(np.float64)
    brier = (p - failed) ** 2
    progress = P["frame"] / np.maximum(P["length"] - 1, 1)
    stage = np.minimum((progress * STAGES).astype(int), STAGES - 1)
    per_task, by_stage = {}, {}
    for i, name in enumerate(tasks):
        mask = P["task"] == i
        if mask.any():
            per_task[name] = {
                "auroc": auroc(p[mask], failed[mask]),
                "bce": float(bce[mask].mean()),
                "brier": float(brier[mask].mean()),
                "failure_rate": float(failed[mask].mean()),
                "mean_pred_failure_prob": float(p[mask].mean()),
            }
    for k in range(STAGES):
        mask = stage == k
        if mask.any():
            by_stage[f"stage{k}_of_{STAGES}"] = {
                "auroc": auroc(p[mask], failed[mask]),
                "bce": float(bce[mask].mean()),
                "failure_rate": float(failed[mask].mean()),
                "count": int(mask.sum()),
            }
    return {
        "bce": float(bce.mean()),
        "auroc": auroc(p, failed),
        "brier": float(brier.mean()),
        "accuracy": float(((p >= 0.5) == failed).mean()),
        "mean_pred_failure_prob": float(p.mean()),
        "actual_failure_rate": float(failed.mean()),
        "mean_pred_failure_prob_given_failure": float(p[failed].mean()) if failed.any() else None,
        "mean_pred_failure_prob_given_success": float(p[~failed].mean()) if (~failed).any() else None,
        "per_task": per_task,
        "by_progress_stage": by_stage,
    }


def reconstruction_report(
    P: Mapping[str, np.ndarray], model: Any, tasks: list[str], penalties: list[float]
) -> dict[str, Any]:
    step = model.duration_config.step_penalty
    width = model.return_bucket_width()
    dur, p = torch.as_tensor(P["dur_return"]), torch.as_tensor(P["p_fail"])
    report: dict[str, Any] = {"bucket_width": width}
    for penalty in penalties:
        truth = ground_truth_return(P["steps"], P["success"], penalty, step).numpy()
        entry: dict[str, Any] = {"mean_true_return": float(truth.mean())}
        for variant, hard in (("prob", False), ("hard", True)):
            error = np.abs(reconstruct_return(dur, p, penalty, hard=hard).numpy() - truth)
            entry[variant] = {
                "mae": float(error.mean()),
                "bucket_error": float(error.mean() / width),
                "per_task_mae": _mean_by(error, P["task"], tasks),
                "per_outcome_mae": {
                    "success": float(error[P["success"]].mean()) if P["success"].any() else None,
                    "failure": float(error[~P["success"]].mean()) if (~P["success"]).any() else None,
                },
            }
        report[f"C{penalty:g}"] = entry
    return report


def state_value_source(
    P: Mapping[str, np.ndarray], primary: float, model: Any
) -> tuple[str | None, tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """The state-value estimate for the advantages, with checks on any marginalized one."""
    notes: dict[str, Any] = {}
    marginal = (P["m_dur_return"], P["m_p_fail"]) if "m_dur_return" in P else None
    state_only = (P["v_dur_return"], P["v_p_fail"]) if "v_dur_return" in P else None

    def value(source: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        return source[0] - primary * source[1]

    q = P["dur_return"] - primary * P["p_fail"]
    if marginal is not None:
        notes["marginalized_q"] = {
            "mean_abs_q_minus_v": float(np.abs(q - value(marginal)).mean()),
            "corr_q_v": float(np.corrcoef(q, value(marginal))[0, 1]),
        }
        if state_only is not None:
            notes["marginalized_q"]["mean_abs_vs_state_only"] = float(
                np.abs(value(marginal) - value(state_only)).mean()
            )
            notes["marginalized_q"]["corr_vs_state_only"] = float(
                np.corrcoef(value(marginal), value(state_only))[0, 1]
            )
    if state_only is not None:
        return "state_only_critic", state_only, notes
    if marginal is not None:
        return "marginalized_q", marginal, notes
    return None, None, notes


def advantage_report(
    P: Mapping[str, np.ndarray],
    model: Any,
    tasks: list[str],
    penalties: list[float],
    *,
    source: tuple[np.ndarray, np.ndarray],
    n_steps: list[int],
    anchor_stride: int,
    near_zero: float,
) -> dict[str, Any]:
    step = model.duration_config.step_penalty
    report: dict[str, Any] = {}
    for penalty in penalties:
        truth = ground_truth_return(P["steps"], P["success"], penalty, step).numpy().astype(np.float64)
        q = (P["dur_return"] - penalty * P["p_fail"]).astype(np.float64)
        v = (source[0] - penalty * source[1]).astype(np.float64)
        estimates = {"monte_carlo": monte_carlo_advantage(truth, v), "q_minus_v": q - v}
        for n in n_steps:
            estimates[f"n_step_{n}"] = n_step_advantage(
                episode=P["episode"], frame=P["frame"], length=P["length"], success=P["success"],
                returns=truth, values=v, n=n, anchor_stride=anchor_stride,
                step_penalty=step, failure_penalty=penalty,
            )
        entry = {}
        for name, advantage in estimates.items():
            entry[name] = {
                "all": advantage_summary(advantage, near_zero),
                "outcome": {
                    "success": advantage_summary(advantage[P["success"]], near_zero),
                    "failure": advantage_summary(advantage[~P["success"]], near_zero),
                },
                "task": {
                    task: advantage_summary(advantage[P["task"] == i], near_zero)
                    for i, task in enumerate(tasks) if (P["task"] == i).any()
                },
            }
        report[f"C{penalty:g}"] = entry
    return report


def flatten(prefix: str, value: Any, out: dict[str, float]) -> dict[str, float]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            flatten(f"{prefix}/{key}", item, out)
    elif isinstance(value, (int, float)):
        out[prefix] = float(value)
    return out


def scalar_metrics(report: Mapping[str, Any], primary: float) -> dict[str, float]:
    """Everything except the per-task advantage tables of the non-primary penalties."""
    metrics = flatten("eval", report, {})
    skip = [f"/advantage/{c}/" for c in report.get("advantage", {}) if c != f"C{primary:g}"]
    return {k: v for k, v in metrics.items() if not (any(s in k for s in skip) and "/task/" in k)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Training config of the factorized critic.")
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="A checkpoint directory (best, final or a step).")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--failure-penalties", type=float, nargs="+", default=list(DEFAULT_PENALTIES))
    parser.add_argument("--primary-penalty", type=float, default=1200.0, help="Headline penalty; must be in the sweep.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--state-critic-config", type=Path, help="Training config of a critic trained with input.use_actions false.")
    parser.add_argument("--state-critic-checkpoint", type=Path)
    parser.add_argument("--marginal-samples", type=int, default=0,
                        help="Estimate V by averaging Q over this many same-task action chunks from other episodes.")
    parser.add_argument("--n-steps", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--near-zero", type=float, default=12.0, help="Half-width of the near-zero advantage band, in return units.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="JSON report; default is next to the checkpoint.")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--wandb-group")
    args = parser.parse_args(argv)
    if args.primary_penalty not in args.failure_penalties:
        parser.error("--primary-penalty must be one of --failure-penalties.")
    if bool(args.state_critic_config) != bool(args.state_critic_checkpoint):
        parser.error("Give --state-critic-config and --state-critic-checkpoint together.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model, step, model_config, data_config, loader, groups, context = load_evaluation(
        args.config, args.data_config, args.checkpoint, args.split, args.batch_size, args.num_workers
    )
    state_model = None
    if args.state_critic_config:
        state_model, _ = load_critic(
            args.state_critic_config, args.data_config, args.state_critic_checkpoint, *context
        )
        if state_model.use_actions:
            raise ValueError("The state-only critic must be trained with input.use_actions false.")
    tasks = list(model.task_names)
    penalties = [float(c) for c in args.failure_penalties]
    P = collect_predictions(
        model, groups, loader, state_model=state_model, marginal_samples=args.marginal_samples, seed=args.seed
    )
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint), "step": step, "split": args.split,
        "anchors": len(P["frame"]),
        "duration": duration_report(P, model, tasks),
        "outcome": outcome_report(P, tasks),
        "reconstruction": reconstruction_report(P, model, tasks, penalties),
        "note": "Do not pick the failure penalty by return MAE: it falls as the penalty shrinks.",
    }
    if "future_l1" in P and P["future_valid"].any():
        report["future_prediction_l1"] = float(P["future_l1"][P["future_valid"]].mean())
    label, source, notes = state_value_source(P, args.primary_penalty, model)
    report["advantage_state_value"] = label
    report["advantage_state_value_checks"] = notes
    if source is not None:
        report["advantage"] = advantage_report(
            P, model, tasks, penalties, source=source, n_steps=args.n_steps,
            anchor_stride=int(data_config["latents"]["anchor_stride"]), near_zero=args.near_zero,
        )
    output = args.output or args.checkpoint / f"evaluation-{args.split}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    primary = report["reconstruction"][f"C{args.primary_penalty:g}"]
    print(f"{args.split}: {report['anchors']} anchors at update {step}; report written to {output}")
    print(f"  duration CE {report['duration']['cross_entropy']:.4f}  E[d] MAE {report['duration']['expected_duration_mae']:.2f} steps")
    print(f"  outcome AUROC {report['outcome']['auroc']}  BCE {report['outcome']['bce']:.4f}  Brier {report['outcome']['brier']:.4f}")
    print(f"  C={args.primary_penalty:g}: return MAE {primary['prob']['mae']:.2f} (hard {primary['hard']['mae']:.2f})")
    if args.wandb:
        logger = ExperimentLogger(
            {"console": False, "wandb": {
                "enabled": True, "project": args.wandb_project, "entity": args.wandb_entity,
                "run_name": args.wandb_run_name, "run_id": args.wandb_run_id, "group": args.wandb_group,
                "job_type": "evaluation",
            }},
            {"model": model_config, "evaluation": {k: str(v) for k, v in vars(args).items()}},
            repository_root=Path(__file__).resolve().parents[1],
            default_run_name=f"eval-{args.split}-{step}",
        )
        logger.log_metrics(scalar_metrics(report, args.primary_penalty), step=step)
        logger.close()


if __name__ == "__main__":
    main()
