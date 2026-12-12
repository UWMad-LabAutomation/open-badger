"""Run the three GR00T post-training experiments side by side on one multi-GPU SageMaker instance.

SageMaker starts this module inside the GR00T image (``badger cloud groot``). It downloads the pre-training
checkpoint once, points a copy of the training config at the job's input channels, and starts ``badger groot train``
for SL, RECAP and RECAP+ as three processes, each pinned to its own GPU. The runs share nothing at run time: each has
its own output directory under the checkpoint directory (synced to S3), W&B run and CUDA device.

A failed run does not stop the others; the job exits non-zero once all three have ended if any of them failed.

With ``--sequential`` the experiments instead run one after another on a single GPU, in the order given. A run that dies
with CUDA out of memory is retried once with half the micro-batch and twice the accumulation (same effective batch).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import yaml

from open_badger.config import read_config
from open_badger.launch.sagemaker import CHECKPOINT_DIR, DATASET_DIR, INPUTS_DIR, OUTPUT_DATA_DIR

EXPERIMENTS = ("sl", "recap", "recap_plus")
RESOLVED_CONFIG = Path("/opt/ml/groot_config.yaml")
THREADS_PER_RUN = 8
STOP_GRACE_SECONDS = 60.0


def gpu_count() -> int:
    """Number of GPUs on the instance, from ``nvidia-smi -L``."""
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    return sum(line.startswith("GPU ") for line in listing.splitlines())


def resolve_config(config: Mapping[str, Any], dataset_dir: Path, inputs_dir: Path, checkpoint: Path | None) -> dict[str, Any]:
    """The training config with the job's input locations (and the downloaded checkpoint) in place of the repository paths."""
    resolved = copy.deepcopy(dict(config))
    resolved["data"]["datasets"] = {task: str(dataset_dir / task) for task in config["data"]["datasets"]}
    resolved["data"]["subset"] = str(inputs_dir / "subset.json")
    resolved["data"]["labels"] = str(inputs_dir / "advantage_labels.parquet")
    if checkpoint is not None:
        resolved["model"]["path"] = str(checkpoint)
    return resolved


def missing_inputs(resolved: Mapping[str, Any]) -> list[str]:
    """Input paths of a resolved config that do not exist."""
    paths = [*resolved["data"]["datasets"].values(), resolved["data"]["subset"], resolved["data"]["labels"]]
    return [path for path in paths if not Path(path).exists()]


def build_commands(
    modes: Sequence[str],
    gpus: Sequence[int],
    config_path: Path,
    job_name: str,
    checkpoint_root: Path,
    *,
    wandb: bool = False,
    max_steps: int | None = None,
    audit_only: bool = False,
    batch: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """One ``badger groot train`` command per mode: its arguments and the environment that pins it to a GPU and a W&B run."""
    commands = []
    for mode, gpu in zip(modes, gpus, strict=True):
        output_dir = checkpoint_root / mode
        argv = [
            sys.executable, "-m", "open_badger", "groot", "train",
            "--config", str(config_path), "--mode", mode, "--output-dir", str(output_dir),
        ]
        if wandb:
            argv += ["--wandb", "--wandb-run-name", f"{job_name}-{mode}"]
        if max_steps is not None:
            argv += ["--max-steps", str(max_steps)]
        if audit_only:
            argv += ["--audit-only"]
        if batch is not None:
            argv += ["--micro-batch-size", str(batch[0]), "--grad-accumulation", str(batch[1])]
        if any(output_dir.glob("checkpoint-*")):
            argv += ["--resume"]
        env = {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "OMP_NUM_THREADS": str(THREADS_PER_RUN),
            # A restarted job reuses the job name, so each run continues its own W&B run.
            "WANDB_RUN_ID": f"{job_name}-{mode}",
            "WANDB_RESUME": "allow",
            "WANDB_RUN_GROUP": job_name,
        }
        commands.append({"mode": mode, "gpu": gpu, "argv": argv, "env": env, "output_dir": str(output_dir)})
    return commands


def run_all(
    commands: Sequence[Mapping[str, Any]],
    *,
    popen: Callable[..., Any] = subprocess.Popen,
    stream: TextIO | None = None,
    stop: threading.Event | None = None,
    poll_seconds: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Start every command, prefix each output line with its mode, and wait for all of them; ``{mode: gpu, returncode, seconds}``."""
    stream = stream or sys.stdout
    lock = threading.Lock()
    processes: dict[str, Any] = {}
    started: dict[str, float] = {}
    ended: dict[str, float] = {}
    threads = []

    out_of_memory: set[str] = set()

    def pump(mode: str, pipe: Any) -> None:
        for line in pipe:
            if "out of memory" in line.lower():
                out_of_memory.add(mode)
            with lock:
                stream.write(f"[{mode}] {line if line.endswith(chr(10)) else line + chr(10)}")
                stream.flush()

    for command in commands:
        mode = command["mode"]
        processes[mode] = popen(
            list(command["argv"]), env={**os.environ, **command["env"]}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        started[mode] = time.monotonic()
        thread = threading.Thread(target=pump, args=(mode, processes[mode].stdout), daemon=True)
        thread.start()
        threads.append(thread)

    stopping_since: float | None = None
    while True:
        running = [mode for mode, process in processes.items() if process.poll() is None]
        for mode in processes:
            if mode not in running:
                ended.setdefault(mode, time.monotonic())
        if not running:
            break
        if stop is not None and stop.is_set():
            if stopping_since is None:
                stopping_since = time.monotonic()
                for mode in running:
                    processes[mode].terminate()
            elif time.monotonic() - stopping_since > STOP_GRACE_SECONDS:
                for mode in running:
                    processes[mode].kill()
        time.sleep(poll_seconds)
    for thread in threads:
        thread.join()
    return {
        mode: {"gpu": next(c["gpu"] for c in commands if c["mode"] == mode), "returncode": int(process.poll()),
               "seconds": round(ended.get(mode, time.monotonic()) - started[mode], 1), "oom": mode in out_of_memory}
        for mode, process in processes.items()
    }


def run_sequential(
    modes: Sequence[str],
    gpu: int,
    config_path: Path,
    job_name: str,
    checkpoint_root: Path,
    *,
    fallback: tuple[int, int] | None = None,
    runner: Callable[..., dict[str, dict[str, Any]]] = run_all,
    **options: Any,
) -> dict[str, dict[str, Any]]:
    """Run the modes one after another on one GPU; a run that hits CUDA out of memory is retried once with ``fallback`` (micro-batch, accumulation).

    A failure does not stop the later modes. Each result carries the ``attempts`` made and the ``batch`` of the last one.
    """
    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        batch = None
        for attempt in (1, 2):
            command = build_commands([mode], [gpu], config_path, job_name, checkpoint_root, batch=batch, **options)
            result = runner(command)[mode]
            result.update(attempts=attempt, batch=batch)
            if result["returncode"] == 0 or not result.get("oom") or fallback is None or attempt == 2:
                break
            print(f"{mode}: CUDA out of memory, retrying with micro-batch {fallback[0]} x accumulation {fallback[1]}", flush=True)
            batch = fallback
        results[mode] = result
    return results


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of the in-container job."""
    parser = argparse.ArgumentParser(prog="groot_job", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/models/groot_n1_5.yaml"))
    parser.add_argument("--modes", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--gpus", type=int, nargs="+", default=None, help="GPU index of each mode (default 0, 1, 2).")
    parser.add_argument("--sequential", action="store_true", help="Run the modes one after another on one GPU (--gpus gives it, default 0).")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="Override optimization.max_steps (probe runs).")
    parser.add_argument("--audit-only", action="store_true", help="Load the model and print the parameter counts only.")
    parser.add_argument("--dataset-dir", type=Path, default=Path(DATASET_DIR))
    parser.add_argument("--inputs-dir", type=Path, default=Path(INPUTS_DIR))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument("--summary-dir", type=Path, default=Path(OUTPUT_DATA_DIR))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Prepare the shared inputs, run the experiments in parallel and write ``groot_job.json``."""
    args = build_parser().parse_args(argv)
    config = read_config(args.config)
    if args.sequential:
        gpus = args.gpus if args.gpus is not None else [0]
        if len(gpus) != 1:
            raise SystemExit(f"--sequential uses one GPU, got {gpus}.")
    else:
        gpus = args.gpus if args.gpus is not None else list(range(len(args.modes)))
        if len(gpus) != len(args.modes) or len(set(gpus)) != len(gpus):
            raise SystemExit(f"Need one distinct GPU per mode: modes {args.modes}, gpus {gpus}.")
    available = gpu_count()
    if available <= max(gpus):
        raise SystemExit(f"GPU {max(gpus)} requested but the instance has {available}.")
    job_name = os.environ.get("OPEN_BADGER_JOB_NAME", "groot-local")

    from open_badger.groot.train import resolve_checkpoint

    checkpoint = resolve_checkpoint(config["model"])
    resolved = resolve_config(config, args.dataset_dir, args.inputs_dir, checkpoint)
    missing = missing_inputs(resolved)
    if missing:
        raise SystemExit(f"Missing job inputs: {missing}")
    RESOLVED_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    RESOLVED_CONFIG.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    options = {"wandb": args.wandb, "max_steps": args.max_steps, "audit_only": args.audit_only}
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    if args.sequential:
        batch = resolved["optimization"]
        fallback = (batch["micro_batch_size"] // 2, batch["grad_accumulation"] * 2) if batch["micro_batch_size"] > 1 else None
        print(f"sequential on GPU {gpus[0]}: {' -> '.join(args.modes)}; out-of-memory fallback {fallback}", flush=True)
        results = run_sequential(
            args.modes, gpus[0], RESOLVED_CONFIG, job_name, args.checkpoint_dir, fallback=fallback,
            runner=lambda commands: run_all(commands, stop=stop), **options,
        )
    else:
        commands = build_commands(args.modes, gpus, RESOLVED_CONFIG, job_name, args.checkpoint_dir, **options)
        for command in commands:
            print(f"{command['mode']}: GPU {command['gpu']} -> {command['output_dir']}", flush=True)
        results = run_all(commands, stop=stop)

    args.summary_dir.mkdir(parents=True, exist_ok=True)
    summary = {"job": job_name, "checkpoint": str(checkpoint), "runs": results}
    (args.summary_dir / "groot_job.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for mode, result in results.items():
        print(f"{mode}: exit {result['returncode']} after {result['seconds']} s on GPU {result['gpu']}", flush=True)
    failed = [mode for mode, result in results.items() if result["returncode"] != 0]
    if failed:
        print(f"Failed: {failed}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
