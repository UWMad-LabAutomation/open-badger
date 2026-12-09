"""Token-level V-JEPA and robot-state outcome divergence, with noise floors and temporal evolution.

Compares autonomous GR00T rollouts of one task at identical absolute timesteps, independently for
each of the 1,536 V-JEPA tokens (3 cameras x 2 tubelets x 16x16 grid), each robot state dimension,
and combined visual+state distances. Human demonstrations are excluded through the data config's
``source_filter``. Every mode is a stage that can run alone and resumes from its saved files:

  benchmark    time one task/timestep, report GPU memory and storage estimates
  precision    quantify what the BF16 cache can resolve
  visual       per-token statistics for every task and timestep   (needs GPU and the latent cache)
  state        per-dimension robot-state statistics and layout documentation
  select       choose informative tokens on one half of the episodes and test them on the other
  informative  distances over the selected tokens (reads the latents again)
  joint        visual + state combinations over the alpha sweep
  temporal     onset, persistence and recovery tables from the saved statistics
  plots        every figure, regenerated from saved statistics only

See configs/analysis/token_divergence.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from open_badger.analysis.channels import (
    AnalysisOptions,
    ChannelAnalyzer,
    permutation_keys,
    seed_for,
    task_half_assignment,
)
from open_badger.analysis.distances import TaskPlan, build_task_plans, write_json
from open_badger.analysis.state import (
    StateChannels,
    frame_before,
    load_episode_states,
    state_layout,
    state_statistics,
)
from open_badger.analysis.temporal import (
    TemporalConfig,
    fwer_adjusted,
    load_series,
    pair_scale,
    select_informative,
    temporal_summary,
)
from open_badger.analysis.tokens import (
    StatStore,
    TokenGeometry,
    analyze_visual_timestep,
    disable_reduced_precision,
    eligible,
    load_token_stack,
    token_distances,
)
from open_badger.data.latents import LatentCache
from open_badger.data.lerobot import observation_history_stride
from open_badger.data.provenance import excluded_episodes
from open_badger.data.returns import OUTCOMES_RELATIVE_PATH, load_episode_records
from open_badger.training.training import load_training_config

STAGES = ("benchmark", "precision", "visual", "state", "select", "informative", "joint", "temporal", "plots")


class Setup:
    """Everything resolved from the config: dataset, cache, geometry, training episodes and per-task plans."""

    def __init__(self, config: dict[str, Any], args: argparse.Namespace) -> None:
        self.config = config
        self.root = Path(REPO_ROOT)
        self.output = self.resolve(config["output_root"])
        model_config, self.data_config = load_training_config(self.resolve(config["job"]))
        source = self.data_config["source"]
        self.dataset_root = self.resolve(source["root"])
        outcomes_path = source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH
        self.records = load_episode_records(self.resolve(outcomes_path))
        if not self.data_config.get("source_filter"):
            raise ValueError(
                "This analysis excludes human demonstrations: the job's data config needs a source_filter."
            )
        excluded = excluded_episodes(self.records, self.data_config["source_filter"], self.records)
        split = json.loads(self.resolve(self.data_config["split"]["path"]).read_text(encoding="utf-8"))
        test = {int(e) for e in split["test_episodes"]}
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
        self.options = AnalysisOptions.from_mapping(config)
        self.temporal = TemporalConfig.from_mapping(config)
        self.cache_dir = self.resolve(self.data_config["latents"]["cache_dir"])
        self.cache_meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.geometry = TokenGeometry.from_meta(self.cache_meta, config.get("tokens"))
        self.visual = StatStore(self.output / "visual")
        self.state = StatStore(self.output / "state")
        self.informative = StatStore(self.output / "informative")
        self.joint = StatStore(self.output / "joint")
        self.stat_seed = self.options.seed

    def resolve(self, path: str | Path) -> Path:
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
        cache = LatentCache(self.cache_dir)
        sampling = self.data_config.get("sampling", {}) or {}
        fps = float(json.loads((self.dataset_root / "meta/info.json").read_text())["fps"])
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

    # -- per-task context --

    def keys(self, plan: TaskPlan) -> torch.Tensor:
        return permutation_keys(seed_for(self.stat_seed, "keys", plan.task), self.options.permutations, len(plan.episodes))

    def halves(self, plan: TaskPlan) -> np.ndarray:
        return task_half_assignment(np.array(plan.success), self.options.halves, seed_for(self.stat_seed, "task-halves", plan.task))

    def scenes(self, plan: TaskPlan) -> np.ndarray | None:
        key = self.options.scene_key
        if not key:
            return None
        parts = ("layout_id",) if key == "layout" else ("layout_id", "style_id")
        return np.array([":".join(str(self.records[e][p]) for p in parts) for e in plan.episodes])

    def success(self, plan: TaskPlan, frame: int) -> np.ndarray:
        return np.array([plan.success[i] for i in plan.active(frame)], dtype=bool)

    def meta_arrays(self, plan: TaskPlan, frame: int, success: np.ndarray) -> dict[str, Any]:
        positions = plan.active(frame)
        return {
            "episodes": np.array([plan.episodes[i] for i in positions], dtype=np.int64),
            "success": success,
            "episode_lengths": np.array([plan.lengths[i] for i in positions], dtype=np.int64),
            "timestep": np.array(frame),
            "n_success": np.array(int(success.sum())),
            "n_failure": np.array(int((~success).sum())),
        }

    def check_fresh(self, store: StatStore, plan: TaskPlan, frame: int) -> bool:
        if not store.has(plan.task, frame):
            return False
        expected = [plan.episodes[i] for i in plan.active(frame)]
        if store.load(plan.task, frame)["episodes"].tolist() != expected:
            raise ValueError(
                f"{store.path(plan.task, frame)} was computed for other episodes than the current selection; "
                "use another output_root or delete the stale statistics."
            )
        return True


def prepare_device(device: torch.device) -> None:
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"distance.device is {device} but CUDA is not available (check --runtime=nvidia, or pass --device cpu).")
    torch.cuda.init()
    torch.zeros(1, device=device)


# ---- visual -----------------------------------------------------------------------------------


def visual_options(setup: Setup) -> dict[str, Any]:
    d = setup.config["distance"]
    method = "cdist" if d["method"] == "auto" else d["method"]
    return {"method": method, "verify_samples": int(d["verify_samples"]), "max_relative_error": float(d["max_relative_error"])}


def visual_step(setup: Setup, plan: TaskPlan, frame: int, stack: torch.Tensor, device: torch.device, keys, halves, scenes,
                options: dict[str, Any], timings: dict[str, float] | None = None):
    positions = plan.active(frame)
    success = setup.success(plan, frame)
    arrays, info = analyze_visual_timestep(
        stack, setup.geometry, success, keys[:, positions], setup.options, device,
        scenes=None if scenes is None else scenes[positions], halves=halves[:, positions],
        seed=seed_for(setup.stat_seed, plan.task, frame), timings=timings, **options,
    )
    arrays.update(setup.meta_arrays(plan, frame, success))
    arrays["eligible"] = np.array(True)
    for key, value in info.items():
        arrays[f"info_{key}"] = np.array(value)
    return arrays


def run_visual(setup: Setup, device: torch.device) -> None:
    cache = setup.open_cache()
    options = visual_options(setup)
    min_per_class = setup.options.min_per_class
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool, ThreadPoolExecutor(1) as prefetch:
        for plan in setup.plans:
            keys, halves, scenes = setup.keys(plan), setup.halves(plan), setup.scenes(plan)
            todo = []
            for frame in plan.timesteps:
                if setup.check_fresh(setup.visual, plan, frame):
                    continue
                success = setup.success(plan, frame)
                if not eligible(success, min_per_class):
                    setup.visual.save(plan.task, frame, {**setup.meta_arrays(plan, frame, success), "eligible": np.array(False)})
                else:
                    todo.append(frame)
            print(f"[{plan.task}] {len(plan.timesteps) - len(todo)}/{len(plan.timesteps)} timesteps saved, {len(todo)} to compute", flush=True)
            pending = prefetch.submit(load_token_stack, cache, plan, todo[0], pool) if todo else None
            for index, frame in enumerate(todo):
                started = time.monotonic()
                stack = pending.result()
                pending = prefetch.submit(load_token_stack, cache, plan, todo[index + 1], pool) if index + 1 < len(todo) else None
                loaded = time.monotonic()
                arrays = visual_step(setup, plan, frame, stack, device, keys, halves, scenes, options)
                setup.visual.save(plan.task, frame, arrays)
                print(f"[{plan.task}] frame {frame} N={arrays['episodes'].size} wait {loaded - started:.1f}s "
                      f"compute {time.monotonic() - loaded:.1f}s", flush=True)
            if device.type == "cuda":
                print(f"[{plan.task}] peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()


# ---- state ------------------------------------------------------------------------------------


def state_scales(states: dict[int, np.ndarray], plan: TaskPlan, channels: StateChannels, device: torch.device) -> dict[str, float]:
    """Label-free mean pairwise distance of every component over all timesteps (training episodes only)."""
    totals: dict[str, float] = {}
    pairs = 0.0
    for frame in plan.timesteps:
        positions = plan.active(frame)
        if len(positions) < 2:
            continue
        now = torch.as_tensor(np.stack([states[plan.episodes[i]][frame] for i in positions]), device=device)
        before = {d: torch.as_tensor(np.stack([frame_before(states[plan.episodes[i]], frame, d) for i in positions]), device=device)
                  for d in channels.deltas}
        n = len(positions)
        count = n * (n - 1) / 2
        for name, matrix in channels.components(now, before).items():
            totals[name] = totals.get(name, 0.0) + float(matrix.sum().item()) / 2.0
        pairs += count
    return {name: value / pairs for name, value in totals.items()}


def run_state(setup: Setup, device: torch.device) -> None:
    deltas = [int(d) for d in setup.config["state"]["deltas"]]
    channels = StateChannels(deltas)
    setup.state.root.mkdir(parents=True, exist_ok=True)
    write_json(setup.state.root / "layout.json", {"components": state_layout(), "channels": channels.units(), "deltas": deltas})
    min_per_class = setup.options.min_per_class
    for plan in setup.plans:
        states = load_episode_states(setup.dataset_root, plan.episodes)
        lengths = dict(zip(plan.episodes, plan.lengths))
        write_json(setup.state.root / plan.task / "statistics.json", state_statistics(states, lengths))
        scales = state_scales(states, plan, channels, device)
        write_json(setup.state.root / plan.task / "scales.json", scales)
        keys, halves, scenes = setup.keys(plan), setup.halves(plan), setup.scenes(plan)
        done = 0
        for frame in plan.timesteps:
            if setup.check_fresh(setup.state, plan, frame):
                done += 1
                continue
            positions = plan.active(frame)
            success = setup.success(plan, frame)
            if not eligible(success, min_per_class):
                setup.state.save(plan.task, frame, {**setup.meta_arrays(plan, frame, success), "eligible": np.array(False)})
                continue
            now = torch.as_tensor(np.stack([states[plan.episodes[i]][frame] for i in positions]), device=device)
            before = {d: torch.as_tensor(np.stack([frame_before(states[plan.episodes[i]], frame, d) for i in positions]), device=device)
                      for d in deltas}
            tensor = channels.channels(channels.components(now, before), scales)
            analyzer = ChannelAnalyzer(
                success, keys[:, positions], setup.options, device, scenes=None if scenes is None else scenes[positions],
                halves=halves[:, positions], seed=seed_for(setup.stat_seed, "state", plan.task, frame), channels=len(channels.names),
            )
            defined = np.array([not (name.startswith("d") and "/" in name and int(name[1:name.index("/")]) > frame) for name in channels.names])
            analyzer.process(tensor, slice(0, len(channels.names)), valid=defined)
            arrays = analyzer.finish()
            for key, value in arrays.items():
                if value.shape[-1] == len(defined) and not key.endswith("max_abs_z_perm"):
                    value[..., ~defined] = np.nan
            arrays.update(setup.meta_arrays(plan, frame, success))
            arrays["eligible"] = np.array(True)
            arrays["D_vector_proper"] = tensor[channels.names.index("vector_proper")].float().cpu().numpy()
            arrays["D_vector_naive"] = tensor[channels.names.index("vector_naive")].float().cpu().numpy()
            setup.state.save(plan.task, frame, arrays)
        print(f"[{plan.task}] state statistics saved ({len(plan.timesteps) - done} timesteps)", flush=True)


# ---- selection and informative-token distances --------------------------------------------------


def run_select(setup: Setup) -> None:
    directory = setup.output / "selection"
    for plan in setup.plans:
        series = load_series(setup.visual, plan.task, ("half_auroc",))
        if "half_auroc" not in series.arrays:
            raise FileNotFoundError(f"Run the visual stage first: no per-token statistics for {plan.task}.")
        half = series.arrays["half_auroc"]
        splits = half.shape[1] // 2
        per_split = []
        for split in range(splits):
            cfg = TemporalConfig(**{**setup.temporal.__dict__, "selection_split": split})
            result = select_informative(half, series.frames, series.eligible, split, cfg, seed_for(setup.stat_seed, "selection", plan.task, split))
            per_split.append(result)
        chosen = per_split[setup.temporal.selection_split]
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / f"{plan.task}.npz", weights=chosen["weights"], tokens=np.array(chosen["tokens"]),
            direction=np.array(chosen["direction"]), in_half_a=setup.halves(plan)[setup.temporal.selection_split],
        )
        summary = {k: v for k, v in chosen.items() if k != "weights"}
        write_json(directory / f"{plan.task}.json", {"selected": summary, "all_splits": [{k: v for k, v in r.items() if k not in ("weights", "tokens", "direction")} for r in per_split]})
        held = [r["A_to_B"]["held_out_score"] for r in per_split]
        print(f"[{plan.task}] selected {len(chosen['tokens'])} tokens; held-out mean AUROC excess "
              f"{np.mean(held):+.4f} over {splits} splits (random tokens: "
              f"{np.mean([r['A_to_B']['random_tokens_held_out_mean'] for r in per_split]):+.4f})", flush=True)


def load_selection(setup: Setup, task: str) -> dict[str, np.ndarray]:
    path = setup.output / "selection" / f"{task}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Run the select stage first: {path} is missing.")
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}


def run_informative(setup: Setup, device: torch.device) -> None:
    cache = setup.open_cache()
    method = visual_options(setup)["method"]
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool:
        for plan in setup.plans:
            selection = load_selection(setup, plan.task)
            tokens = torch.as_tensor(selection["tokens"], device=device)
            weights = torch.as_tensor(selection["weights"][selection["tokens"]], dtype=torch.float64, device=device)
            weights = weights / weights.sum()
            for frame in plan.timesteps:
                if setup.informative.has(plan.task, frame) or not setup.visual.has(plan.task, frame):
                    continue
                saved = setup.visual.load(plan.task, frame)
                if not saved["eligible"]:
                    continue
                stack = load_token_stack(cache, plan, frame, pool).to(device)
                d = token_distances(stack[:, tokens], slice(None), method=method).double()
                d_inf = (d * weights[:, None, None]).sum(0).float().cpu().numpy()
                setup.informative.save(plan.task, frame, {"D_inf": d_inf, "episodes": saved["episodes"], "eligible": np.array(True)})
            print(f"[{plan.task}] informative-token distances saved", flush=True)


# ---- joint ------------------------------------------------------------------------------------


def joint_variant(
    name: str, d_visual: np.ndarray, d_state: np.ndarray, subset: np.ndarray, success: np.ndarray, episodes: np.ndarray,
    keys: torch.Tensor, alphas: list[float], options: AnalysisOptions, device: torch.device, seed: int,
) -> dict[str, np.ndarray]:
    """Statistics of ``alpha * d_visual + (1 - alpha) * d_state`` (each scaled by its mean pair distance) over ``subset``."""
    mask = np.flatnonzero(subset)
    sub_success = success[mask]
    if not eligible(sub_success, options.min_per_class):
        return {}
    d_vis = d_visual.astype(np.float64) / pair_scale(d_visual)
    stack = np.stack([a * d_vis + (1 - a) * d_state for a in alphas])[:, mask][:, :, mask]
    analyzer = ChannelAnalyzer(sub_success, keys[:, mask], options, device, scenes=None, halves=None, seed=seed, channels=len(alphas))
    analyzer.process(torch.as_tensor(stack, device=device), slice(0, len(alphas)))
    out = {f"{name}__{k}": v for k, v in analyzer.finish().items()}
    out[f"{name}__episodes"] = episodes[mask]
    return out


def run_joint(setup: Setup, device: torch.device) -> None:
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    options = setup.options
    for plan in setup.plans:
        keys = setup.keys(plan)
        selection = load_selection(setup, plan.task) if setup.informative.frames(plan.task) else None
        held_out = None if selection is None else ~selection["in_half_a"].astype(bool)
        for frame in plan.timesteps:
            if setup.joint.has(plan.task, frame) or not (setup.visual.has(plan.task, frame) and setup.state.has(plan.task, frame)):
                continue
            visual, state = setup.visual.load(plan.task, frame), setup.state.load(plan.task, frame)
            if not visual["eligible"]:
                continue
            positions = np.asarray(plan.active(frame))
            success = visual["success"].astype(bool)
            d_state = state["D_vector_proper"].astype(np.float64) / pair_scale(state["D_vector_proper"])
            seed = seed_for(setup.stat_seed, "joint", plan.task, frame)
            shared = (success, visual["episodes"], keys[:, positions], alphas, options, device, seed)
            out = joint_variant("complete", visual["D_all"], d_state, np.ones(len(success), dtype=bool), *shared)
            if selection is not None and setup.informative.has(plan.task, frame):
                inf = setup.informative.load(plan.task, frame)
                out.update(joint_variant("informative", inf["D_inf"], d_state, held_out[positions], *shared))
            if out:
                out.update(setup.meta_arrays(plan, frame, success))
                out["eligible"] = np.array(True)
                out["alphas"] = np.array(alphas)
                setup.joint.save(plan.task, frame, out)
        print(f"[{plan.task}] joint statistics saved", flush=True)


# ---- temporal ---------------------------------------------------------------------------------


def channel_table(series, names: list[str], prefix: str, config: TemporalConfig, extra: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    """Onset/persistence/recovery rows for every channel of a statistics family."""
    rel, z, auroc = series.arrays[f"{prefix}rel_div"], series.arrays[f"{prefix}rel_div_z"], series.arrays[f"{prefix}auroc"]
    null_max = series.arrays[f"{prefix}rel_div_max_abs_z_perm"]
    _, p_task = fwer_adjusted(z, null_max, series.eligible)
    rows = []
    for k, name in enumerate(names):
        row = {"task": series.task, "channel": name, **(extra[k] if extra else {})}
        row.update(temporal_summary(series.frames, rel[:, k], z[:, k], p_task[:, k], auroc[:, k], config))
        rows.append(row)
    return pd.DataFrame(rows)


def long_table(series, names: list[str], prefix: str) -> pd.DataFrame:
    """Every per-channel statistic at every eligible timestep as one tidy table (full precision, unrounded)."""
    stats = {k[len(prefix):]: v for k, v in series.arrays.items()
             if k.startswith(prefix) and v.ndim == 2 and v.shape[1] == len(names) and (prefix or "__" not in k)}
    index = np.flatnonzero(series.eligible & np.array([np.isfinite(v).any() for v in next(iter(stats.values()))])) if stats else []
    rows = []
    for t in index:
        for k, name in enumerate(names):
            rows.append({"task": series.task, "frame": int(series.frames[t]), "channel": name,
                         "n_success": int(series.n_success[t]), "n_failure": int(series.n_failure[t]),
                         **{key: values[t, k] for key, values in stats.items()}})
    return pd.DataFrame(rows)


def run_temporal(setup: Setup) -> None:
    out = setup.output / "temporal"
    out.mkdir(parents=True, exist_ok=True)
    token_rows = setup.geometry.table()
    state_names = StateChannels([int(d) for d in setup.config["state"]["deltas"]]).names
    frames_token, frames_state, frames_joint = [], [], []
    for plan in setup.plans:
        if setup.visual.frames(plan.task):
            series = load_series(setup.visual, plan.task)
            if "rel_div_z" in series.arrays:
                frames_token.append(channel_table(series, [str(r["token"]) for r in token_rows], "", setup.temporal, token_rows))
        if setup.state.frames(plan.task):
            series = load_series(setup.state, plan.task)
            if "rel_div_z" in series.arrays:
                frames_state.append(channel_table(series, list(state_names), "", setup.temporal))
        if setup.joint.frames(plan.task):
            series = load_series(setup.joint, plan.task)
            alphas = [float(a) for a in setup.config["joint"]["alphas"]]
            for variant in ("complete", "informative"):
                if f"{variant}__rel_div_z" in series.arrays:
                    frames_joint.append(channel_table(series, [f"{variant}/alpha={a:g}" for a in alphas], f"{variant}__", setup.temporal))
    for plan in setup.plans:
        for store, label, names, prefixes in (
            (setup.state, "state", list(state_names), ("",)),
            (setup.joint, "joint", [f"alpha={float(a):g}" for a in setup.config["joint"]["alphas"]], ("complete__", "informative__")),
        ):
            if store.frames(plan.task):
                series = load_series(store, plan.task)
                for prefix in prefixes:
                    table = long_table(series, names, prefix)
                    if len(table):
                        target = out / f"series_{label}{'_' + prefix.rstrip('_') if prefix else ''}_{plan.task}.csv"
                        table.to_csv(target, index=False, float_format="%.17g")
    for name, parts in (("tokens", frames_token), ("state", frames_state), ("joint", frames_joint)):
        if not parts:
            continue
        table = pd.concat(parts, ignore_index=True)
        table.to_csv(out / f"temporal_{name}.csv", index=False)
        print(f"Wrote {out / f'temporal_{name}.csv'} ({len(table)} rows)")
    if frames_token:
        table = pd.concat(frames_token, ignore_index=True)
        table["sustained"] = table["first_sustained_frame"].notna()
        consistency = table.groupby("channel").agg(
            tasks_sustained=("sustained", "sum"), mean_fraction_significant=("fraction_significant", "mean"),
            mean_peak_z=("peak_z", "mean"), mean_auroc=("mean_auroc", "mean"),
            camera=("camera", "first"), tubelet=("tubelet", "first"), row=("row", "first"), col=("col", "first"),
        ).reset_index().sort_values(["tasks_sustained", "mean_fraction_significant"], ascending=False)
        consistency.to_csv(out / "token_consistency.csv", index=False)


# ---- benchmark and precision ---------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pick_frame(plan: TaskPlan, setup: Setup, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    counts = [(len(plan.active(t)), t) for t in plan.timesteps if eligible(setup.success(plan, t), setup.options.min_per_class)]
    return max(counts)[1]


def run_benchmark(setup: Setup, device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    plan = setup.plans[0]
    frame = pick_frame(plan, setup, args.timestep or (setup.config.get("benchmark", {}) or {}).get("timestep"))
    cache = setup.open_cache()
    options = visual_options(setup)
    positions = plan.active(frame)
    report: dict[str, Any] = {"task": plan.task, "frame": frame, "episodes": len(positions), "device": str(device),
                              "tokens": setup.geometry.count, "channels": int(setup.cache_meta["embed_dim"]),
                              "statistics": {k: v for k, v in vars(setup.options).items()}}
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool:
        started = time.monotonic()
        stack = load_token_stack(cache, plan, frame, pool)
        report["read_seconds"] = time.monotonic() - started
    report["clip_stack_gib_bf16"] = stack.numel() * 2 / 2**30
    keys, halves, scenes = setup.keys(plan), setup.halves(plan), setup.scenes(plan)
    methods = ["cdist"] + ([] if args.skip_tiled else ["tiled"])
    report["methods"] = {}
    for method in methods:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timings: dict[str, float] = {}
        _sync(device)
        started = time.monotonic()
        arrays = visual_step(setup, plan, frame, stack, device, keys, halves, scenes, {**options, "method": method}, timings)
        _sync(device)
        report["methods"][method] = {
            "total_seconds": time.monotonic() - started, **timings,
            "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
            "max_relative_error_vs_float64": float(arrays["info_max_relative_error_vs_float64"]),
        }
    setup.visual.root.mkdir(parents=True, exist_ok=True)
    size = setup.visual.save("_benchmark", frame, arrays).stat().st_size
    (setup.visual.root / "_benchmark" / f"t{frame:05d}.npz").unlink()
    (setup.visual.root / "_benchmark").rmdir()
    matrix_bytes = (arrays["D_all"].nbytes + arrays["D_groups"].nbytes)
    stat_bytes = size - matrix_bytes
    fastest = min(report["methods"], key=lambda m: report["methods"][m]["total_seconds"])
    base = report["methods"][fastest]["total_seconds"]
    estimate = {"timesteps": 0, "compute_seconds": 0.0, "read_gib": 0.0, "stat_gib": 0.0, "all_token_pair_distances_tib": 0.0}
    n_ref = len(positions)
    for p in setup.plans:
        for t in p.timesteps:
            s = setup.success(p, t)
            if not eligible(s, setup.options.min_per_class):
                continue
            n = len(s)
            estimate["timesteps"] += 1
            estimate["compute_seconds"] += base * ((n / n_ref) ** 2 * 0.8 + 0.2)
            estimate["read_gib"] += n * setup.geometry.count * int(setup.cache_meta["embed_dim"]) * 2 / 2**30
            estimate["stat_gib"] += (stat_bytes + matrix_bytes * (n / n_ref) ** 2) / 2**30
            estimate["all_token_pair_distances_tib"] += n * (n - 1) / 2 * setup.geometry.count * 4 / 2**40
    report["bytes_per_timestep_file"] = size
    report["estimate_selected_tasks"] = estimate
    write_json(setup.output / "benchmark.json", report)
    print(json.dumps(report, indent=2, default=float))
    return report


def run_precision(setup: Setup, device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    """What the BF16 cache can resolve: format limits and the effect of one more rounding step."""
    plan = setup.plans[0]
    frame = pick_frame(plan, setup, args.timestep)
    cache = setup.open_cache()
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool:
        stack = load_token_stack(cache, plan, frame, pool).to(device)
    success = setup.success(plan, frame)
    x = stack.float()
    generator = torch.Generator(device=device).manual_seed(0)
    exponent = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    half_ulp = torch.exp2(exponent - 7) / 2  # BF16 keeps 7 explicit mantissa bits
    noisy = x + (torch.rand(x.shape, generator=generator, device=device) * 2 - 1) * half_ulp
    keys = setup.keys(plan)
    positions = plan.active(frame)
    options = AnalysisOptions(**{**vars(setup.options), "bootstrap": 0, "permutations": 0, "knn_permutations": 0, "halves": 0, "matched": 0, "scene_key": None})
    results = {}
    for name, data in (("cache", x), ("requantized", noisy)):
        analyzer = ChannelAnalyzer(success, keys[:, positions], options, device, channels=x.shape[1], knn=False)
        for t0 in range(0, x.shape[1], options.token_chunk):
            sl = slice(t0, min(t0 + options.token_chunk, x.shape[1]))
            analyzer.process(token_distances(data, sl), sl)
        results[name] = analyzer.finish()
    rel_cache, rel_noisy = results["cache"]["rel_div"], results["requantized"]["rel_div"]
    d_cache, d_noisy = results["cache"]["mean_all"], results["requantized"]["mean_all"]
    change = rel_noisy - rel_cache
    report = {
        "task": plan.task, "frame": frame, "episodes": len(positions),
        "bf16": {"explicit_mantissa_bits": 7, "max_relative_rounding_error": 2.0**-8,
                 "rms_relative_rounding_error_approx": 2.0**-8 / 3**0.5, "accumulation": "float32 (cdist) with float64 aggregate statistics"},
        "median_abs_latent_value": float(x.abs().median()),
        "relative_change_of_token_distance_after_extra_rounding": {
            "median": float(np.median(np.abs((d_noisy - d_cache) / d_cache))),
            "max": float(np.max(np.abs((d_noisy - d_cache) / d_cache)))},
        "relative_divergence": {
            "observed_abs_median": float(np.nanmedian(np.abs(rel_cache))),
            "observed_abs_p99": float(np.nanpercentile(np.abs(rel_cache), 99)),
            "std_of_change_after_extra_rounding": float(np.nanstd(change)),
            "max_abs_change_after_extra_rounding": float(np.nanmax(np.abs(change))),
            "fraction_of_tokens_with_abs_divergence_below_that_std": float(np.nanmean(np.abs(rel_cache) < np.nanstd(change)))},
        "note": "The cache is already rounded to BF16, so the unrounded FP32 latents are unknown; one extra "
                "independent half-ulp rounding of every element estimates the size of the rounding noise in the distances.",
    }
    write_json(setup.output / "precision.json", report)
    print(json.dumps(report, indent=2, default=float))
    return report


def run_plots(setup: Setup, args: argparse.Namespace) -> None:
    from open_badger.analysis.token_plots import make_all_plots

    make_all_plots(setup, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/analysis/token_divergence.yaml")
    parser.add_argument("--stage", nargs="+", choices=(*STAGES, "all"), help="Stages to run (default: the config's stages).")
    parser.add_argument("--task-set", help="Name from the config's task_sets.")
    parser.add_argument("--tasks", nargs="+", help="Individual tasks; overrides --task-set.")
    parser.add_argument("--device", help="Override distance.device.")
    parser.add_argument("--method", choices=("auto", "cdist", "tiled"), help="Override distance.method.")
    parser.add_argument("--timestep", type=int, help="Frame for benchmark/precision (default: the most active eligible frame).")
    parser.add_argument("--skip-tiled", action="store_true", help="Benchmark only torch.cdist.")
    parser.add_argument("--only", nargs="+", help="Restrict plots to these kinds (see plots.kinds).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.device:
        config["distance"]["device"] = args.device
    if args.method:
        config["distance"]["method"] = args.method
    stages = args.stage or config["stages"]
    stages = list(STAGES) if "all" in stages else stages
    setup = Setup(config, args)
    device = torch.device(config["distance"]["device"])
    prepare_device(device)
    disable_reduced_precision()
    print(f"Task set {setup.label!r}: {[p.task for p in setup.plans]}; {sum(len(p.episodes) for p in setup.plans)} "
          f"GR00T rollout training episodes; {setup.geometry.count} tokens per observation; stages {stages}")
    runners = {
        "benchmark": lambda: run_benchmark(setup, device, args),
        "precision": lambda: run_precision(setup, device, args),
        "visual": lambda: run_visual(setup, device),
        "state": lambda: run_state(setup, device),
        "select": lambda: run_select(setup),
        "informative": lambda: run_informative(setup, device),
        "joint": lambda: run_joint(setup, device),
        "temporal": lambda: run_temporal(setup),
        "plots": lambda: run_plots(setup, args),
    }
    for stage in STAGES:
        if stage in stages:
            print(f"== {stage}", flush=True)
            runners[stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
