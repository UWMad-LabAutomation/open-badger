"""The simulation evaluation inside a SageMaker job (``badger cloud sim``, simulation image).

``--mode gate`` replays recorded episodes (``badger sim gate``). ``--mode eval`` evaluates the given policies one after
another; each policy's scenes are split over ``workers`` processes that each load the policy and their own environments.
Checkpoints come from input channels named after the policies (``pretrain_all`` downloads the pre-training checkpoint).
Results go under the checkpoint directory, which SageMaker syncs to S3, so a restarted job resumes; the report is written
when every policy has finished.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from open_badger.launch.sagemaker import CHECKPOINT_DIR, DATASET_DIR, INPUTS_DIR, OUTPUT_DATA_DIR

RESOLVED_CONFIG = Path("/opt/ml/sim_config.yaml")
CHANNELS_DIR = Path("/opt/ml/input/data")
MANIFEST_NAME = "scenes.json"


def resolve_config(config: Mapping[str, Any], dataset_dir: Path, inputs_dir: Path, results_dir: Path) -> dict[str, Any]:
    """The evaluation config with the job's dataset, manifest and result locations."""
    resolved = copy.deepcopy(dict(config))
    for task, spec in resolved["tasks"].items():
        spec["dataset"] = str(dataset_dir / task)
    resolved["scenes"]["manifest"] = str(inputs_dir / MANIFEST_NAME)
    resolved["output_dir"] = str(results_dir)
    return resolved


def policy_checkpoint(name: str, spec: Mapping[str, Any], channels_dir: Path, training_config: Path) -> Path:
    """A policy's local checkpoint: its input channel, or the downloaded pre-training checkpoint for ``checkpoint: null``."""
    if spec.get("checkpoint") is None:
        from open_badger.groot.train import resolve_checkpoint

        return resolve_checkpoint(yaml.safe_load(training_config.read_text(encoding="utf-8"))["model"])
    path = channels_dir / name
    if not (path / "config.json").is_file():
        raise SystemExit(f"Policy {name}: no config.json in channel {path}.")
    return path


def worker_commands(policy: str, checkpoint: Path, config_path: Path, workers: int, limit: int | None) -> list[list[str]]:
    base = [sys.executable, "-m", "open_badger", "sim", "eval", "--config", str(config_path), "--policy", policy,
            "--checkpoint", str(checkpoint), "--shards", str(workers)]
    extra = ["--limit", str(limit)] if limit is not None else []
    return [[*base, "--shard", str(i), *extra] for i in range(workers)]


def run_workers(commands: Sequence[Sequence[str]], prefix: str) -> list[int]:
    """Start every command, prefix its output lines, and wait for all of them."""
    threads_each = str(max(1, (os.cpu_count() or 1) // max(1, len(commands))))
    env = {**os.environ, "OMP_NUM_THREADS": threads_each, "MKL_NUM_THREADS": threads_each}
    processes = [subprocess.Popen(list(c), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env) for c in commands]

    def pump(index: int, process: subprocess.Popen) -> None:
        for line in process.stdout:  # type: ignore[union-attr]
            print(f"[{prefix}:{index}] {line}", end="", flush=True)

    threads = [threading.Thread(target=pump, args=(i, p), daemon=True) for i, p in enumerate(processes)]
    for thread in threads:
        thread.start()
    codes = [p.wait() for p in processes]
    for thread in threads:
        thread.join()
    return codes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sim_job", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/sim.yaml"))
    parser.add_argument("--mode", choices=("gate", "eval"), default="eval")
    parser.add_argument("--policies", nargs="+", default=None, help="Default: every policy in the config.")
    parser.add_argument("--workers", type=int, default=None, help="Default: rollout.workers of the config.")
    parser.add_argument("--limit", type=int, default=None, help="Episodes per worker (probe runs).")
    parser.add_argument("--dataset-dir", type=Path, default=Path(DATASET_DIR))
    parser.add_argument("--inputs-dir", type=Path, default=Path(INPUTS_DIR))
    parser.add_argument("--channels-dir", type=Path, default=CHANNELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=Path(CHECKPOINT_DIR) / "sim")
    parser.add_argument("--summary-dir", type=Path, default=Path(OUTPUT_DATA_DIR))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    resolved = resolve_config(config, args.dataset_dir, args.inputs_dir, args.results_dir)
    missing = [spec["dataset"] for spec in resolved["tasks"].values() if not Path(spec["dataset"]).is_dir()]
    if args.mode == "eval" and not Path(resolved["scenes"]["manifest"]).is_file():
        missing.append(resolved["scenes"]["manifest"])
    if missing:
        raise SystemExit(f"Missing job inputs: {missing}")
    RESOLVED_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    RESOLVED_CONFIG.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} results -> {args.results_dir}", flush=True)

    if args.mode == "gate":
        code = run_workers([[sys.executable, "-m", "open_badger", "sim", "gate", "--config", str(RESOLVED_CONFIG),
                             "--output-dir", str(args.results_dir / "gate")]], "gate")[0]
        gate = args.results_dir / "gate" / "gate.json"
        if gate.is_file():
            (args.summary_dir / "gate.json").write_text(gate.read_text(encoding="utf-8"), encoding="utf-8")
        return code

    policies = args.policies or list(resolved["policies"])
    workers = args.workers or int(resolved["rollout"]["workers"])
    summary: dict[str, Any] = {}
    for policy in policies:
        checkpoint = policy_checkpoint(policy, resolved["policies"][policy], args.channels_dir, Path(resolved["training_config"]))
        print(f"{policy}: {checkpoint}, {workers} workers", flush=True)
        started = time.time()
        codes = run_workers(worker_commands(policy, checkpoint, RESOLVED_CONFIG, workers, args.limit), policy)
        summary[policy] = {"checkpoint": str(checkpoint), "worker_exit_codes": codes, "seconds": round(time.time() - started)}
        print(f"{policy}: exit codes {codes} after {summary[policy]['seconds']} s", flush=True)

    from open_badger.sim.stats import main as report

    report(["--results-dir", str(args.results_dir)])
    for name in ("report.json", "report.md"):
        if (args.results_dir / name).is_file():
            (args.summary_dir / name).write_text((args.results_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
    (args.summary_dir / "sim_job.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    failed = [p for p, s in summary.items() if any(s["worker_exit_codes"])]
    if failed:
        print(f"Failed: {failed}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
