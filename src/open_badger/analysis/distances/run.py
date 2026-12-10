"""Exhaustive pairwise latent distance analysis of successful versus failed trajectories.

  --stage benchmark   time one frame of one task (reads, both distance methods, GPU memory, storage)
  --stage distances   compute and save the exact distance matrices (resumable)
  --stage metrics     recompute tables, summaries, plots and W&B from the saved matrices
  --stage all         distances, then metrics   (default)

Nothing here trains or changes a critic, and the latent cache is only read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from open_badger.analysis.common import (
    TaskPlan,
    build_task_plans,
    prepare_device,
    write_json,
)
from open_badger.analysis.distances.metrics import MetricConfig, observation_metrics
from open_badger.analysis.distances.store import (
    METHODS,
    DistanceStore,
    estimate_costs,
    float64_corner_error,
    load_stack,
    pairwise_mean_l1,
)
from open_badger.analysis.distances.tables import macro_timesteps, task_tables
from open_badger.config import load_training_config
from open_badger.data.latents import LatentCache
from open_badger.data.lerobot import observation_history_stride
from open_badger.data.provenance import excluded_episodes
from open_badger.data.returns import OUTCOMES_RELATIVE_PATH, load_episode_records

REPO_ROOT = Path(__file__).resolve().parents[4]

class Setup:
    """Everything resolved from the analysis config: dataset, cache, episodes, tasks and plans."""

    def __init__(self, config: dict[str, Any], args: argparse.Namespace) -> None:
        self.config = config
        self.root = Path(REPO_ROOT)
        self.output = self.resolve(config["output_root"])
        model_config, self.data_config = load_training_config(self.resolve(config["job"]))
        source = self.data_config["source"]
        outcomes_path = source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH
        self.records = load_episode_records(self.resolve(outcomes_path))
        split = json.loads(self.resolve(self.data_config["split"]["path"]).read_text(encoding="utf-8"))
        test = {int(e) for e in split["test_episodes"]}
        excluded = excluded_episodes(self.records, self.data_config.get("source_filter"), self.records)
        self.training_pool = sorted(
            e for e, r in self.records.items() if r["split"] == "train" and e not in test and e not in excluded
        )
        dataset_tasks = sorted({str(r["task"]) for r in self.records.values()})
        self.label, tasks = self._select_tasks(config, args, dataset_tasks)
        self.task_names = list((model_config.get("input", {}) or {}).get("task_names") or dataset_tasks)
        sampling = self.data_config.get("sampling", {}) or {}
        self.stride = int(self.data_config["latents"]["anchor_stride"])
        self.horizon = int(sampling.get("action_horizon", 0))
        self.plans = build_task_plans(
            self.records, self.training_pool, tasks, self.task_names, anchor_stride=self.stride, horizon=self.horizon
        )
        self.metric_config = MetricConfig.from_mapping(config)
        self.store = DistanceStore(self.output / "distances")
        self.cache_dir = self.resolve(self.data_config["latents"]["cache_dir"])
        self.dataset_tasks = dataset_tasks

    def resolve(self, path: str | Path) -> Path:
        """``path`` relative to the repository root unless it is absolute."""
        path = Path(path)
        return path if path.is_absolute() else self.root / path

    @staticmethod
    def _select_tasks(config: dict[str, Any], args: argparse.Namespace, dataset_tasks: list[str]):
        if args.tasks:
            tasks, label = list(args.tasks), "custom-" + "-".join(args.tasks)
        else:
            label = args.task_set or config["task_set"]
            selection = config["task_sets"][label]
            tasks = dataset_tasks if selection == "all" else list(selection)
        unknown = sorted(set(tasks) - set(dataset_tasks))
        if unknown:
            raise ValueError(f"Unknown tasks {unknown}; the dataset has {dataset_tasks}.")
        return label, tasks

    def open_cache(self) -> LatentCache:
        """The latent cache, checked against the job's sampling settings."""
        cache = LatentCache(self.cache_dir)
        sampling = self.data_config.get("sampling", {}) or {}
        fps = float(json.loads((self.resolve(self.data_config["source"]["root"]) / "meta/info.json").read_text())["fps"])
        cache.check(
            {
                "camera_keys": list(self.data_config["features"]["image_keys"]),
                "history_steps": int(sampling.get("observation_history_steps", 1)),
                "history_stride": observation_history_stride(sampling, fps=fps),
                "anchor_stride": self.stride,
                "horizon": self.horizon,
            }
        )
        return cache

    def alternative_plans(self) -> dict[str, list[TaskPlan]]:
        """Plans of every named task set, for cost estimates."""
        plans = {}
        for label, selection in self.config["task_sets"].items():
            tasks = self.dataset_tasks if selection == "all" else list(selection)
            if set(tasks) - set(self.dataset_tasks):
                continue
            plans[label] = build_task_plans(
                self.records, self.training_pool, tasks, self.task_names, anchor_stride=self.stride, horizon=self.horizon
            )
        return plans

    def data_config_for_frames(self) -> dict[str, Any]:
        """The data config with an absolute dataset root, for reading camera frames."""
        config = dict(self.data_config)
        config["source"] = {**config["source"], "root": str(self.resolve(config["source"]["root"]))}
        return config

    @property
    def num_elements(self) -> int:
        """Values per cached clip: cameras x tokens x channels."""
        meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        return len(meta["camera_keys"]) * int(meta["tokens_per_camera"]) * int(meta["embed_dim"])


def distance_options(config: dict[str, Any]) -> dict[str, Any]:
    """Distance method and chunk sizes from the ``distance`` block."""
    d = config["distance"]
    return {"method": "cdist" if d["method"] == "auto" else d["method"], "row_chunk": int(d["row_chunk"]), "col_chunk": int(d["col_chunk"]),
            "feature_chunk": int(d["feature_chunk"])}


def run_distances(setup: Setup, device: torch.device) -> None:
    """Compute and save the distance matrices of every task and frame not saved yet."""
    cache = setup.open_cache()
    options = distance_options(setup.config)
    threads = int(setup.config["distance"]["io_threads"])
    with ThreadPoolExecutor(threads) as pool, ThreadPoolExecutor(1) as prefetch:
        for plan in setup.plans:
            todo = [t for t in plan.timesteps if not setup.store.is_complete(plan, t)]
            print(f"[{plan.task}] {len(plan.timesteps) - len(todo)}/{len(plan.timesteps)} timesteps already saved", flush=True)
            pending = prefetch.submit(load_stack, cache, plan, todo[0], pool) if todo else None
            for index, frame in enumerate(todo):
                started = time.monotonic()
                stack = pending.result()
                pending = prefetch.submit(load_stack, cache, plan, todo[index + 1], pool) if index + 1 < len(todo) else None
                loaded = time.monotonic()
                x = stack.to(device)
                distances = pairwise_mean_l1(x, **options)
                error = float64_corner_error(x, distances, int(setup.config["distance"]["verify_corner"]))
                limit = float(setup.config["distance"]["max_relative_error"])
                if error > limit and setup.config["distance"]["method"] == "auto" and options["method"] == "cdist":
                    print(f"torch.cdist is off by {error:.2e} (relative); switching to the tiled method.", flush=True)
                    options["method"] = "tiled"
                    distances = pairwise_mean_l1(x, **options)
                    error = float64_corner_error(x, distances, int(setup.config["distance"]["verify_corner"]))
                if error > limit:
                    raise RuntimeError(
                        f"{options['method']} distances differ from a float64 recomputation by {error:.2e} "
                        f"(relative) at {plan.task} frame {frame}, above distance.max_relative_error={limit:g}; "
                        "use distance.method: tiled or relax the limit."
                    )
                setup.store.save(plan, frame, distances.cpu().numpy(), x.shape[1])
                del x, distances, stack
                print(f"[{plan.task}] frame {frame} N={len(plan.active(frame))} "
                      f"wait {loaded - started:.1f}s compute {time.monotonic() - loaded:.1f}s", flush=True)
            if device.type == "cuda":
                print(f"[{plan.task}] peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()




def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_benchmark(setup: Setup, device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    """Time one frame with both distance methods and estimate the cost of the whole run."""
    plan = setup.plans[0]
    benchmark = setup.config.get("benchmark", {}) or {}
    frame = args.timestep if args.timestep is not None else benchmark.get("timestep")
    if frame is None:
        counts = plan.counts()
        frame = plan.timesteps[int(np.argmax(counts))]
    positions = plan.active(int(frame))
    cache = setup.open_cache()
    options = distance_options(setup.config)
    report: dict[str, Any] = {"task": plan.task, "frame": int(frame), "episodes": len(positions),
                              "device": str(device), "num_elements": setup.num_elements}

    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool:
        started = time.monotonic()
        stack = load_stack(cache, plan, int(frame), pool)
        read_seconds = time.monotonic() - started
    report["read_seconds"] = read_seconds
    report["read_gb_per_second"] = stack.numel() * stack.element_size() / 2**30 / max(read_seconds, 1e-9)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    x = stack.to(device)
    _sync(device)
    report["host_to_device_seconds"] = time.monotonic() - started

    results, reference = {}, None
    for method in METHODS:
        if method == "tiled" and args.skip_tiled:
            continue
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(int(benchmark.get("repeats", 3)) + 1):
            _sync(device)
            started = time.monotonic()
            distances = pairwise_mean_l1(x, **{**options, "method": method})
            _sync(device)
            times.append(time.monotonic() - started)
        pairs = len(positions) * (len(positions) - 1) / 2
        results[method] = {
            "seconds_after_warmup": float(np.median(times[1:])) if len(times) > 1 else times[0],
            "first_call_seconds": times[0],
            "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
        }
        results[method]["pairs_per_second"] = pairs / results[method]["seconds_after_warmup"]
        results[method]["max_relative_error_vs_float64"] = float64_corner_error(
            x, distances, int(setup.config["distance"]["verify_corner"])
        )
        if reference is None:
            reference = distances.cpu().numpy()
        else:
            results[method]["max_abs_difference_to_first_method"] = float(np.nanmax(np.abs(distances.cpu().numpy() - reference)))
    report["methods"] = results
    limit = float(setup.config["distance"]["max_relative_error"])
    accurate = {m: r for m, r in results.items() if r["max_relative_error_vs_float64"] <= limit}
    report["max_relative_error_allowed"] = limit
    if not accurate:
        raise RuntimeError(f"No distance method meets distance.max_relative_error={limit:g}: {results}")
    fastest = min(accurate, key=lambda m: accurate[m]["seconds_after_warmup"])
    report["fastest_accurate_method"] = fastest
    report["configured_method"] = options["method"]
    report["configured_method_meets_limit"] = options["method"] in accurate
    saved = observation_metrics(reference, np.array([plan.success[i] for i in positions]), setup.metric_config)
    frame_table = pd.DataFrame(saved)
    report["observation_csv_bytes_per_row_estimate"] = len(frame_table.to_csv(index=False).encode()) / max(1, len(frame_table)) + 200

    clip_bytes = setup.num_elements * 2
    estimates = {}
    for name, selection in (("selected", setup.plans), *setup.alternative_plans().items()):
        costs = estimate_costs(selection, setup.num_elements, clip_bytes)
        seconds_read = costs["read_bytes"] / 2**30 / report["read_gb_per_second"]
        seconds_compute = costs["distinct_pairs"] / results[fastest]["pairs_per_second"]
        costs["estimated_read_seconds"] = seconds_read
        costs["estimated_compute_seconds"] = seconds_compute
        costs["estimated_total_hours_if_not_overlapped"] = (seconds_read + seconds_compute) / 3600
        costs["estimated_total_hours_if_fully_overlapped"] = max(seconds_read, seconds_compute) / 3600
        costs["observation_csv_gb"] = costs["observations"] * report["observation_csv_bytes_per_row_estimate"] / 2**30
        costs["distance_matrix_mb"] = costs["distance_matrix_bytes"] / 2**20
        estimates[name] = costs
    report["estimates"] = estimates
    out = setup.output / "benchmark.json"
    write_json(out, report)
    print(json.dumps(report, indent=2, default=float))
    print(f"Saved {out}")
    return report


def run_metrics(setup: Setup, args: argparse.Namespace) -> None:
    """Tables, summaries, plots, comparisons and W&B logging from the saved distances."""
    config, mc = setup.config, setup.metric_config
    tasks = [p.task for p in setup.plans]
    run_dir = setup.output / "runs" / setup.label
    tables = {}
    plot_paths: dict[str, dict[str, Path]] = {}
    comparison_paths: dict[str, dict[str, Path]] = {}
    plots_enabled = not args.no_plots
    provider = None
    for task in tasks:
        print(f"[{task}] computing metrics", flush=True)
        observations, timesteps, episodes, summary = task_tables(setup.store, task, mc)
        tables[task] = (observations, timesteps, episodes, summary)
        directory = setup.output / "metrics" / task
        directory.mkdir(parents=True, exist_ok=True)
        observations.to_csv(directory / "observations.csv", index=False)
        timesteps.to_csv(directory / "timesteps.csv", index=False)
        episodes.to_csv(directory / "episodes.csv", index=False)
        write_json(directory / "summary.json", summary)
        if plots_enabled:
            from open_badger.analysis.distances.plots import task_plots

            plot_paths[task] = task_plots(
                setup.store, task, observations, timesteps, episodes, mc, setup.output / "plots" / task,
                dpi=int(config["plots"]["dpi"]), min_n=int(config["plots"]["min_episodes"]),
                heatmap_frames=int(config["plots"]["heatmap_frames"]),
            )
            if (config.get("observations", {}) or {}).get("enabled", True) and not args.no_comparisons:
                from open_badger.analysis.common import DatasetFrames
                from open_badger.analysis.distances.comparisons import make_comparisons

                provider = provider or DatasetFrames(setup.data_config_for_frames())
                comparison_paths[task] = make_comparisons(
                    setup.store, task, observations, timesteps, episodes, mc, provider,
                    setup.output / "comparisons" / task, pairs=int(config["observations"]["pairs"]),
                    min_frame=int(config["observations"]["min_frame"]), dpi=int(config["plots"]["dpi"]),
                )

    timestep_tables = {task: t[1] for task, t in tables.items()}
    macro = macro_timesteps(timestep_tables)
    summaries = pd.DataFrame([t[3] for t in tables.values()])
    numeric = summaries.select_dtypes("number").columns
    macro_summary = {c: (float(summaries[c].mean()) if summaries[c].notna().any() else math.nan) for c in numeric}
    run_dir.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(run_dir / "tasks.csv", index=False)
    macro.to_csv(run_dir / "macro_timesteps.csv", index=False)
    pd.concat([t[1] for t in tables.values()], ignore_index=True).to_csv(run_dir / "timesteps_all.csv", index=False)
    pd.concat([t[2] for t in tables.values()], ignore_index=True).to_csv(run_dir / "episodes_all.csv", index=False)
    write_json(run_dir / "summary.json", {
        "label": setup.label, "tasks": tasks, "metric_config": mc.__dict__ | {"all_k": list(mc.all_k)},
        "per_task": {t[3]["task"]: t[3] for t in tables.values()}, "macro_over_tasks": macro_summary,
    })
    if plots_enabled:
        from open_badger.analysis.distances.plots import plot_macro

        plot_paths["macro"] = {"macro_separability": plot_macro(
            timestep_tables, macro, mc, run_dir / "macro_separability.png", int(config["plots"]["dpi"]))}
    print(f"Wrote tables and summaries under {setup.output} (run directory {run_dir})")
    if (config.get("wandb", {}) or {}).get("enabled", True) and not args.no_wandb:
        log_wandb(setup, summaries, macro, timestep_tables, plot_paths, comparison_paths)


def log_wandb(setup, summaries, macro, timesteps, plot_paths, comparison_paths) -> None:
    """Log the per-task and macro curves, the summary table and the figures to W&B."""
    settings = setup.config.get("wandb", {}) or {}
    try:
        import wandb

        run = wandb.init(
            project=settings.get("project"), entity=settings.get("entity"), mode=settings.get("mode"),
            name=settings.get("run_name") or f"latent-distances-{setup.label}",
            group="latent_analysis", job_type="latent_analysis",
            config={"label": setup.label, "tasks": [p.task for p in setup.plans],
                    "metrics": setup.metric_config.__dict__, "distance": setup.config["distance"],
                    "cache": str(setup.cache_dir)},
        )
    except Exception as error:  # a W&B outage must not lose the analysis
        print(f"W&B unavailable ({error!r}); results are saved locally only.", file=sys.stderr)
        return
    for row in summaries.to_dict("records"):
        for key, value in row.items():
            if key != "task" and isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
                run.summary[f"summary/{row['task']}/{key}"] = value
    run.log({"task_summaries": wandb.Table(dataframe=summaries)})
    mc = setup.metric_config
    keys = [f"knn_auroc_k{mc.headline_k}", f"separation_auroc_k{mc.separation_k}", f"balanced_accuracy_k{mc.headline_k}",
            f"mean_entropy_k{mc.headline_k}_failure_queries", "n_success", "n_failure", "between_within_ratio"]
    frames = sorted({int(f) for t in timesteps.values() for f in t["timestep"]})
    for frame in frames:
        payload: dict[str, float] = {}
        for task, table in timesteps.items():
            row = table[table["timestep"] == frame]
            if len(row):
                payload.update({f"timestep/{task}/{k}": float(row[k].iloc[0]) for k in keys if k in row})
        mrow = macro[macro["timestep"] == frame]
        if len(mrow):
            payload.update({f"macro/{k}": float(mrow[k].iloc[0]) for k in keys if k in mrow})
            payload["macro/n_tasks_valid"] = float(mrow["n_tasks_valid"].iloc[0])
        payload["frame"] = frame
        run.log(payload, step=frame)
    for group in (plot_paths, comparison_paths):
        for task, paths in group.items():
            for name, path in paths.items():
                run.log({f"plots/{task}/{name}": wandb.Image(str(path))})
    run.finish()


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``scripts/analyze_latent_distances.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/analysis/distances.yaml")
    parser.add_argument("--stage", choices=("benchmark", "distances", "metrics", "all"), default="all")
    parser.add_argument("--task-set", help="Name from the config's task_sets (six, all17).")
    parser.add_argument("--tasks", nargs="+", help="Individual tasks; overrides --task-set.")
    parser.add_argument("--device", help="Override distance.device.")
    parser.add_argument("--method", choices=(*METHODS, "auto"), help="Override distance.method.")
    parser.add_argument("--timestep", type=int, help="Frame to benchmark (default: the most active frame).")
    parser.add_argument("--skip-tiled", action="store_true", help="Benchmark only torch.cdist.")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-comparisons", action="store_true", help="Skip the camera-frame comparison figures.")
    parser.add_argument("--no-wandb", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected stage of the latent distance analysis."""
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.device:
        config["distance"]["device"] = args.device
    if args.method:
        config["distance"]["method"] = args.method
    setup = Setup(config, args)
    device = torch.device(config["distance"]["device"])
    prepare_device(device)
    print(f"Task set {setup.label!r}: {[p.task for p in setup.plans]}; "
          f"{sum(len(p.episodes) for p in setup.plans)} training episodes; d={setup.num_elements}")
    if args.stage == "benchmark":
        run_benchmark(setup, device, args)
        return 0
    if args.stage in ("distances", "all"):
        run_distances(setup, device)
    if args.stage in ("metrics", "all"):
        run_metrics(setup, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
