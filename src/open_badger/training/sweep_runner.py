"""Run the experiments of a sweep config one after another with the ordinary training entrypoint.

Each experiment gets a generated job YAML (subset episode lists as ``data.overrides``), its own
checkpoint directory, log file and W&B run, and is trained in a fresh ``scripts/train.py`` process,
so GPU memory is released between experiments. A failed experiment is logged and the sweep goes on.

  python scripts/run_sweep.py --dry-run                      # print the plan, launch nothing
  python scripts/run_sweep.py                                # every experiment of every sweep
  python scripts/run_sweep.py --sweep A                      # one sweep
  python scripts/run_sweep.py --experiment B_t06             # one experiment
  python scripts/run_sweep.py --resume                       # continue an interrupted sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from open_badger.training.sweeps import (
    ExperimentPlan,
    SweepPlan,
    build_plan,
    dump_yaml,
    format_matrix,
)

PENDING, RUNNING, COMPLETED, FAILED, INTERRUPTED = (
    "pending", "running", "completed", "failed", "interrupted",
)
MAE = "val/expected_return_mae"
METRICS = {
    "expected_return_mae": MAE,
    "expected_bucket_error": "val/expected_abs_bin_error",
    "loss_q": "val/loss_q",
    "loss_pred": "val/loss_pred",
    "accuracy": "val/accuracy",
}

REPO_ROOT = Path(__file__).resolve().parents[3]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class Layout:
    """Where one experiment keeps its files."""

    def __init__(self, plan: SweepPlan, experiment: ExperimentPlan) -> None:
        self.directory = plan.output_root / experiment.id
        self.job = self.directory / "job.yaml"
        self.manifest = plan.output_root / "manifests" / f"{experiment.id}.json"
        self.log = self.directory / "train.log"
        self.status = self.directory / "status.json"
        self.checkpoints = self.directory / "checkpoints"

    def snapshot(self, name: str) -> dict[str, Any] | None:
        """Metadata of the named checkpoint snapshot (``best`` or ``final``), if written."""
        for path in sorted(self.checkpoints.glob(f"**/{name}/metadata.json")):
            return _read_json(path)
        return None


def _status(layout: Layout) -> dict[str, Any]:
    return _read_json(layout.status) or {"state": PENDING, "attempts": 0, "elapsed_seconds": 0.0}


def _log_values(log: Path) -> dict[str, int]:
    """Counts the training process reported about itself (the last occurrence in the log)."""
    if not log.is_file():
        return {}
    text = log.read_text(encoding="utf-8", errors="replace")
    patterns = {
        ("updates", "batches_per_epoch"): r"Training for (\d+) updates \((\d+) batches per epoch\)",
        ("train_anchors",): r"Training samples: (\d+)\.",
        ("train_episodes",): r"Dataset: [^\n]*?, \d+ frames, (\d+) episodes",
        ("validation_anchors",): r"Validation every \d+ updates on (\d+) frames",
    }
    values: dict[str, int] = {}
    for names, pattern in patterns.items():
        matches = list(re.finditer(pattern, text))
        if matches:
            values.update(zip(names, (int(group) for group in matches[-1].groups())))
    return values


def _plan_check(experiment: ExperimentPlan, reported: Mapping[str, Any]) -> list[str]:
    expected = {
        "updates": experiment.updates,
        "batches_per_epoch": experiment.batches_per_epoch,
        "train_anchors": experiment.train_anchors,
        "train_episodes": len(experiment.train_episodes),
        "validation_anchors": experiment.validation_anchors,
    }
    return [
        f"{name}: planned {value}, training reported {reported[name]}"
        for name, value in expected.items()
        if name in reported and reported[name] != value
    ]


def _pooled(metrics: Mapping[str, float] | None, support: float) -> dict[str, float | None]:
    metrics = metrics or {}
    row: dict[str, float | None] = {name: metrics.get(key) for name, key in METRICS.items()}
    mae = row["expected_return_mae"]
    row["support_normalized_mae"] = None if mae is None else mae / support
    return row


def collect_result(plan: SweepPlan, experiment: ExperimentPlan) -> dict[str, Any]:
    """Status, counts and best and final validation metrics of one experiment."""
    layout = Layout(plan, experiment)
    status = _status(layout)
    reported = _log_values(layout.log)
    best, final = layout.snapshot("best"), layout.snapshot("final")
    row: dict[str, Any] = {
        "id": experiment.id,
        "sweep": experiment.sweep,
        "state": status["state"],
        **{f"setting_{k}": v for k, v in experiment.parameter.items()},
        "tasks": experiment.tasks,
        "train_episodes": len(experiment.train_episodes),
        "train_anchors": experiment.train_anchors,
        "validation_episodes": len(experiment.validation_episodes),
        "validation_anchors": experiment.validation_anchors,
        "planned_updates": experiment.updates,
        "optimizer_updates": None if final is None else final["step"],
        "training_seconds": round(status.get("elapsed_seconds", 0.0), 1),
        "attempts": status.get("attempts", 0),
        "support_width": experiment.support_width,
        "best_step": None if best is None else best["step"],
        "plan_mismatches": _plan_check(experiment, reported),
        "error": status.get("error"),
    }
    for label, snapshot in (("best", best), ("final", final)):
        pooled = _pooled(None if snapshot is None else snapshot.get("metrics"), experiment.support_width)
        row.update({f"{label}_{name}": value for name, value in pooled.items()})
    return row


def write_results(plan: SweepPlan) -> list[dict[str, Any]]:
    """Rebuild ``results.json`` and ``results.csv`` from every experiment."""
    rows = [collect_result(plan, e) for e in plan.experiments]
    _write_json(
        plan.output_root / "results.json",
        {"sweep": plan.name, "updated": _now(), "experiments": rows},
    )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (plan.output_root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: ";".join(v) if isinstance(v, list) and k == "tasks" else json.dumps(v) if isinstance(v, list) else v
                    for k, v in row.items()
                }
            )
    return rows


def _command(plan: SweepPlan, experiment: ExperimentPlan, layout: Layout, status: Mapping[str, Any], wandb: bool) -> list[str]:
    command = [
        sys.executable, "-u", str(REPO_ROOT / "scripts/train.py"),
        "--config", str(layout.job),
        "--checkpoint-dir", str(layout.checkpoints),
        "--resume-from", "auto",
    ]
    settings = plan.config.get("wandb", {}) or {}
    if wandb and settings.get("enabled", True):
        command += [
            "--wandb",
            "--wandb-run-name", experiment.id,
            "--wandb-run-id", status["wandb_run_id"],
            "--wandb-group", plan.name,
        ]
        for flag, key in (("--wandb-project", "project"), ("--wandb-entity", "entity"), ("--wandb-mode", "mode")):
            if settings.get(key):
                command += [flag, str(settings[key])]
    else:
        command += ["--no-wandb"]
    return command


def _terminate(process: subprocess.Popen) -> None:
    """Stop the training process and its DataLoader workers so they release the GPU."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    except ProcessLookupError:
        pass


def _run_process(command: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {_now()} {' '.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                sys.stdout.write(line)
            return process.wait()
        except BaseException:
            _terminate(process)
            raise
        finally:
            # Workers that outlived the parent would keep GPU memory.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def run_experiment(
    plan: SweepPlan, experiment: ExperimentPlan, *, wandb: bool, force: bool
) -> dict[str, Any]:
    """Write the experiment's job file and train it in a fresh process; returns its final status."""
    layout = Layout(plan, experiment)
    status = _status(layout)
    if force and layout.directory.exists():
        superseded = plan.output_root / "_superseded" / f"{experiment.id}-{datetime.now():%Y%m%d-%H%M%S}"
        superseded.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(layout.directory), str(superseded))
        status = {"state": PENDING, "attempts": 0, "elapsed_seconds": 0.0, "restarts": status.get("restarts", 0) + 1}
    status.setdefault("restarts", 0)
    status.setdefault(
        "wandb_run_id", f"{plan.name}-{experiment.id}".lower() + (f"-r{status['restarts']}" if status["restarts"] else "")
    )
    layout.directory.mkdir(parents=True, exist_ok=True)
    dump_yaml(layout.job, experiment.job)
    _write_json(layout.manifest, experiment.manifest())
    status.update(state=RUNNING, attempts=status["attempts"] + 1, started=_now(), error=None)
    _write_json(layout.status, status)
    print(f"\n=== {experiment.id}: attempt {status['attempts']}, {experiment.updates} planned updates ===", flush=True)

    started = time.monotonic()
    try:
        code = _run_process(_command(plan, experiment, layout, status, wandb), layout.log)
    except BaseException:
        status.update(
            state=INTERRUPTED, finished=_now(),
            elapsed_seconds=status["elapsed_seconds"] + time.monotonic() - started,
        )
        _write_json(layout.status, status)
        raise
    status["elapsed_seconds"] += time.monotonic() - started
    status["finished"] = _now()
    final = layout.snapshot("final")
    if code != 0:
        status.update(state=FAILED, error=f"train.py exited with code {code}")
    elif final is None or final["step"] != experiment.updates:
        status.update(
            state=FAILED,
            error=f"training ended without a final snapshot at update {experiment.updates}",
        )
    else:
        status.update(state=COMPLETED, error=None)
    _write_json(layout.status, status)
    return status


def _preflight(plan: SweepPlan, selected: list[ExperimentPlan], *, resume: bool, force: bool) -> list[str]:
    """Experiments that already have state a fresh start would clobber."""
    blocked = []
    for experiment in selected:
        state = _status(Layout(plan, experiment))["state"]
        has_files = Layout(plan, experiment).directory.exists()
        if state == COMPLETED or force or resume or not has_files:
            continue
        blocked.append(f"{experiment.id} ({state})")
    return blocked


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``scripts/run_sweep.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/sweeps/critic_scaling.yaml")
    parser.add_argument("--sweep", nargs="+", default=["all"], help="Sweep keys from the config (A, B) or 'all'.")
    parser.add_argument("--experiment", action="append", help="Run only this experiment id (repeatable).")
    parser.add_argument("--dry-run", action="store_true", help="Print the experiment matrix and launch nothing.")
    parser.add_argument("--resume", action="store_true", help="Continue unfinished experiments from their latest checkpoint.")
    parser.add_argument("--force", action="store_true", help="Move aside any earlier state and restart the selected experiments.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B for every experiment.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Plan the sweep, run the selected experiments one after another and write the results."""
    args = build_parser().parse_args(argv)
    plan = build_plan(args.config, REPO_ROOT)
    try:
        selected = plan.select(args.sweep, args.experiment)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    print(format_matrix(plan, selected))
    if args.dry_run:
        return 0
    blocked = _preflight(plan, selected, resume=args.resume, force=args.force)
    if blocked:
        print(
            f"\nThese experiments already have unfinished state: {', '.join(blocked)}. "
            "Pass --resume to continue them or --force to restart them.",
            file=sys.stderr,
        )
        return 2

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    pause = float(plan.config.get("pause_seconds", 0))
    outcomes: dict[str, str] = {}
    try:
        for index, experiment in enumerate(selected):
            state = _status(Layout(plan, experiment))["state"]
            if state == COMPLETED and not args.force:
                print(f"\n=== {experiment.id}: already completed, skipping ===")
                outcomes[experiment.id] = "skipped (completed)"
                continue
            try:
                status = run_experiment(plan, experiment, wandb=not args.no_wandb, force=args.force)
                outcomes[experiment.id] = status["state"] + ("" if status["state"] == COMPLETED else f": {status['error']}")
            except Exception as error:  # a broken experiment must not stop the sweep
                print(f"\n=== {experiment.id}: runner error {error!r} ===", file=sys.stderr)
                outcomes[experiment.id] = f"failed: {error!r}"
                layout = Layout(plan, experiment)
                status = _status(layout)
                status.update(state=FAILED, error=repr(error))
                _write_json(layout.status, status)
            write_results(plan)
            if pause and index < len(selected) - 1:
                time.sleep(pause)
    except KeyboardInterrupt:
        write_results(plan)
        print("\nInterrupted. Re-run the same command with --resume to continue.", file=sys.stderr)
        return 130

    write_results(plan)
    print("\nSweep summary:")
    for name, outcome in outcomes.items():
        print(f"  {name}: {outcome}")
    print(f"Results: {plan.output_root / 'results.csv'} and {plan.output_root / 'results.json'}")
    return 1 if any(o.startswith("failed") for o in outcomes.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
