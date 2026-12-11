"""``badger groot train``: SL, RECAP or RECAP+ post-training of GR00T N1.5 from one shared pipeline.

Everything except ``--mode`` comes from the config, so the three experiments differ only in the objective (and, for SL,
in training on the subset's successes only). Runs inside the GR00T image (``tools/docker/Dockerfile.groot``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
from pathlib import Path
from typing import Any

import yaml

from open_badger.groot.labels import label_summary, load_anchor_table, make_labels
from open_badger.groot.objective import MODES, ObjectiveConfig
from open_badger.groot.subset import episodes_of, summarize

CHECKPOINT_FILES = ("config.json", "model.safetensors.index.json", "model-*.safetensors", "experiment_cfg/*")
MODE_GROUPS = {"sl": ("success",), "recap": ("success", "failure"), "recap_plus": ("success", "failure")}


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``badger groot train``."""
    parser = argparse.ArgumentParser(prog="badger groot train", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/training/vla/groot.yaml"))
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <output_root>/<mode>.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override optimization.max_steps (smoke runs).")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in the output directory.")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override optimization.micro_batch_size (memory only).")
    parser.add_argument("--grad-accumulation", type=int, default=None, help="Override optimization.grad_accumulation.")
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases.")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--audit-only", action="store_true", help="Load the model, print the trainable/frozen parameter counts and exit.")
    return parser


def resolve_checkpoint(model: dict[str, Any]) -> Path:
    """The pre-training checkpoint on disk: ``model.path`` if given, else the pinned Hugging Face revision (weights only)."""
    if model.get("path"):
        return Path(model["path"])
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        model["repo"], revision=model["revision"], allow_patterns=[f"{model['subfolder']}/{p}" for p in CHECKPOINT_FILES],
    )
    return Path(root) / model["subfolder"]


def file_digest(path: Path) -> str:
    """SHA-256 of a file, to identify the exact checkpoint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_samples(config: dict[str, Any], mode: str) -> tuple[Any, Any]:
    """``(samples, labels)``: the subset's anchor chunks for the mode and the full label table (None for SL)."""
    from open_badger.groot.data import sample_rows

    manifest = json.loads(Path(config["data"]["subset"]).read_text(encoding="utf-8"))
    table = load_anchor_table(Path(config["data"]["labels"]), manifest, config["data"]["value_source"])
    onsets = config["labels"].get("onsets") or {}
    for task, onset in onsets.items():
        found = table[table.task == task].onset.unique().tolist()
        if found != [float(onset)]:
            raise ValueError(f"{task}: configured divergence onset {onset} but the advantage table has {found}.")
    if mode == "sl":
        return sample_rows(table.assign(label=0, weight=1.0), MODE_GROUPS[mode]), None
    labels = make_labels(table, config["labels"]["epsilon"], config["labels"].get("chunk_weights"), config["labels"]["human"] == "positive")
    return sample_rows(labels, MODE_GROUPS[mode]), labels


def training_arguments(config: dict[str, Any], output_dir: Path, args: argparse.Namespace) -> Any:
    """Hugging Face arguments mirroring the official ``gr00t_finetune.py`` recipe with our batch, schedule and checkpointing."""
    from transformers import TrainingArguments

    o, c, w = config["optimization"], config["checkpointing"], config["dataloader"]
    return TrainingArguments(
        output_dir=str(output_dir), run_name=args.wandb_run_name or f"groot-{args.mode}", remove_unused_columns=False,
        gradient_checkpointing=False, bf16=True, tf32=True,
        per_device_train_batch_size=o["micro_batch_size"], gradient_accumulation_steps=o["grad_accumulation"],
        dataloader_num_workers=w["num_workers"], dataloader_pin_memory=False, dataloader_persistent_workers=w["num_workers"] > 0,
        optim="adamw_torch", adam_beta1=o["betas"][0], adam_beta2=o["betas"][1], adam_epsilon=o["eps"],
        learning_rate=o["learning_rate"], weight_decay=o["weight_decay"], warmup_ratio=o["warmup_ratio"],
        lr_scheduler_type="cosine", max_grad_norm=o["max_grad_norm"], max_steps=args.max_steps or o["max_steps"],
        logging_steps=c["logging_steps"], save_strategy="steps", save_steps=c["save_steps"], save_total_limit=c["save_total_limit"],
        report_to=["wandb"] if args.wandb else [], seed=o["seed"], data_seed=o["seed"], do_eval=False, ddp_find_unused_parameters=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Build the data and model, log the resolved configuration, and train (or only audit the parameters)."""
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.micro_batch_size is not None:
        config["optimization"]["micro_batch_size"] = args.micro_batch_size
    if args.grad_accumulation is not None:
        config["optimization"]["grad_accumulation"] = args.grad_accumulation
    output_dir = args.output_dir or Path(config["output_root"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    objective = ObjectiveConfig(args.mode, float(config["objective"]["alpha"]))

    import torch
    from gr00t.experiment.trainer import DualBrainTrainer
    from gr00t.utils.experiment import CheckpointFormatCallback
    from transformers import TrainerCallback, set_seed

    from open_badger.groot.data import RecapCollator, SubsetSamples, build_task_datasets
    from open_badger.groot.model import load_model, parameter_report

    set_seed(config["optimization"]["seed"])
    checkpoint = resolve_checkpoint(config["model"])
    model = load_model(checkpoint, objective)
    report = parameter_report(model)
    print(f"trainable {report['trainable']:,}  frozen {report['frozen']:,}  total {report['total']:,}")
    for name, counts in report["modules"].items():
        print(f"  {name:<55} trainable {counts['trainable']:>13,}  frozen {counts['frozen']:>13,}")
    if args.audit_only:
        return 0

    samples, labels = build_samples(config, args.mode)
    datasets = build_task_datasets({t: Path(p) for t, p in config["data"]["datasets"].items()}, checkpoint, config["data"]["video_backend"])
    train_set = SubsetSamples(datasets, samples, conditioned=objective.conditioned)

    experiment = output_dir / "experiment_cfg"
    shutil.copytree(checkpoint / "experiment_cfg", experiment, dirs_exist_ok=True)
    manifest = json.loads(Path(config["data"]["subset"]).read_text(encoding="utf-8"))
    chosen = episodes_of(manifest, MODE_GROUPS[args.mode])
    resolved = {
        "mode": args.mode, "config": config, "objective": {"mode": objective.mode, "alpha": objective.alpha},
        "effective_batch_size": config["optimization"]["micro_batch_size"] * config["optimization"]["grad_accumulation"],
        "max_steps": args.max_steps or config["optimization"]["max_steps"],
        "checkpoint": {"path": str(checkpoint), "index_sha256": file_digest(checkpoint / "model.safetensors.index.json"),
                       "metadata_sha256": file_digest(experiment / "metadata.json")},
        "parameters": report, "samples": len(train_set), "episodes": summarize(chosen),
        "labels": None if labels is None else label_summary(labels).to_dict("records"),
        "environment": {"python": platform.python_version(), "wandb": args.wandb},
    }
    (output_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2, default=str) + "\n", encoding="utf-8")
    shutil.copy(config["data"]["subset"], output_dir / "subset.json")
    samples.to_csv(output_dir / "samples.csv", index=False)

    class ObjectiveLogger(TrainerCallback):
        """Adds the objective's loss terms to each log line and the resolved config to W&B."""

        def on_train_begin(self, args, state, control, **kwargs):
            if args.report_to and state.is_world_process_zero:
                import wandb

                if wandb.run is not None:
                    wandb.config.update(resolved, allow_val_change=True)

        def on_log(self, args, state, control, model=None, logs=None, **kwargs):
            if logs is not None and hasattr(model, "pop_metrics"):
                logs.update(model.pop_metrics())
            if logs is not None and torch.cuda.is_available():
                logs["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30

    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", config["logging"]["wandb_project"])
        os.environ["WANDB_DIR"] = str(output_dir)
    trainer = DualBrainTrainer(
        model=model, args=training_arguments(config, output_dir, args), train_dataset=train_set,
        data_collator=RecapCollator(), compute_dtype=None,
    )
    trainer.add_callback(CheckpointFormatCallback(run_name=trainer.args.run_name, exp_cfg_dir=experiment))
    trainer.add_callback(ObjectiveLogger())
    print(f"mode {args.mode}: {len(train_set)} samples, {len(chosen)} episodes, effective batch {resolved['effective_batch_size']}, "
          f"{resolved['max_steps']} updates -> {output_dir}")
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    trainer.save_state()
    trainer.save_model(str(output_dir), _internal_call=False)
    return 0
