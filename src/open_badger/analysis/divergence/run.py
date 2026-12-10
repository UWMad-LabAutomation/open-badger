"""Outcome divergence over every episode, with human demonstrations as a separate reference population.

Per task and cached timestep (stride 16) the latents, robot states and their joint distances are
computed once for all active episodes: humans (H), successful rollouts (S) and failed rollouts (F).
Statistics are then taken from blocks of that one distance matrix for two sets:

  all    every autonomous rollout (any split); reference humans: all humans
  train  the rollouts of the training pool (train split minus the fixed test split); reference humans: training humans

Primary result: S vs F within the set, the same statistics as the six-task audit (the ``train`` set
reproduces that audit exactly for its tasks; ``verify`` checks it). Reference result: HS vs HF, how
much farther failed than successful rollouts are from the humans (statistics under ``ref__``), plus
the human-human distances (``hh__``), so all six distance distributions HH, SS, FF, HS, HF, SF exist.

Stages (each resumes from its saved files): verify, benchmark, visual, state, joint, cohort,
temporal, reference, plots, report. See configs/analysis/divergence.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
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
from open_badger.analysis.divergence.channels import (
    AnalysisOptions,
    ChannelAnalyzer,
    permutation_keys,
    seed_for,
    task_half_assignment,
)
from open_badger.analysis.divergence.populations import (
    GROUPS,
    SETS,
    PopulationPlan,
    build_population_plans,
    episode_table,
    speed_summary,
)
from open_badger.analysis.divergence.reference import (
    ReferenceAnalyzer,
    human_pair_statistics,
)
from open_badger.analysis.divergence.state import (
    StateChannels,
    frame_before,
    load_episode_states,
)
from open_badger.analysis.divergence.temporal import (
    TemporalConfig,
    fwer_adjusted,
    load_series,
    pair_scale,
    temporal_summary,
)
from open_badger.analysis.divergence.tokens import (
    StatStore,
    TokenGeometry,
    disable_reduced_precision,
    eligible,
    load_token_stack,
    token_distances,
    verification_error,
)
from open_badger.config import load_training_config
from open_badger.data.latents import LatentCache
from open_badger.data.lerobot import observation_history_stride
from open_badger.data.provenance import excluded_episodes
from open_badger.data.returns import OUTCOMES_RELATIVE_PATH, load_episode_records

REPO_ROOT = Path(__file__).resolve().parents[4]
STAGES = ("verify", "benchmark", "visual", "state", "joint", "cohort", "temporal", "reference", "plots", "report")
GROUP_CODE = {g: i for i, g in enumerate(GROUPS)}
META_KEYS = ("episodes", "success", "episode_lengths", "timestep", "n_success", "n_failure", "n_human", "human_episodes")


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
        """Permutation keys of a task, shared by every timestep."""
        return permutation_keys(seed_for(self.stat_seed, "keys", plan.task), self.options.permutations, len(plan.episodes))

    def halves(self, plan: TaskPlan) -> np.ndarray:
        """Outcome-stratified split-half assignments of a task's episodes."""
        return task_half_assignment(np.array(plan.success), self.options.halves, seed_for(self.stat_seed, "task-halves", plan.task))

    def scenes(self, plan: TaskPlan) -> np.ndarray | None:
        """Scene id of each episode under ``scene_key``, or ``None`` when scenes are not used."""
        key = self.options.scene_key
        if not key:
            return None
        parts = ("layout_id",) if key == "layout" else ("layout_id", "style_id")
        return np.array([":".join(str(self.records[e][p]) for p in parts) for e in plan.episodes])

    def success(self, plan: TaskPlan, frame: int) -> np.ndarray:
        """Outcomes of the episodes active at ``frame``."""
        return np.array([plan.success[i] for i in plan.active(frame)], dtype=bool)

    def meta_arrays(self, plan: TaskPlan, frame: int, success: np.ndarray) -> dict[str, Any]:
        """Episode ids, outcomes and lengths saved next to the statistics of a timestep."""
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
        """Whether statistics for ``frame`` are saved; raises if they were computed for other episodes."""
        if not store.has(plan.task, frame):
            return False
        expected = [plan.episodes[i] for i in plan.active(frame)]
        if store.load(plan.task, frame)["episodes"].tolist() != expected:
            raise ValueError(
                f"{store.path(plan.task, frame)} was computed for other episodes than the current selection; "
                "use another output_root or delete the stale statistics."
            )
        return True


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

def write_temporal_tables(setup: Setup) -> None:
    """Onset, persistence and recovery tables of every token, state and joint channel."""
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


def load_config(path: Path) -> dict[str, Any]:
    """Analysis settings from a YAML file."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---- setup ------------------------------------------------------------------------------------


@dataclass
class SetContext:
    """One analysis set of one task: its rollouts and humans (positions in the plan) and the task-level resampling objects."""

    name: str
    rollouts: list[int]
    humans: list[int]
    success: np.ndarray
    keys: torch.Tensor
    halves: np.ndarray
    scenes_r: np.ndarray
    scenes_h: np.ndarray

    def seed(self, setup: PopulationSetup, *parts: Any) -> int:
        """Seed of one statistic of this set (the ``train`` set keeps the six-task audit's seeds)."""
        return seed_for(setup.stat_seed, *(parts if self.name == "train" else ("all", *parts)))


class PopulationSetup(Setup):
    """Configuration, episodes of the selected tasks (every split, humans included) and the output stores."""

    def __init__(self, config: dict[str, Any], args: argparse.Namespace) -> None:
        self.config = config
        self.root = REPO_ROOT
        self.output = self.resolve(args.output_root or config["output_root"])
        model_config, self.data_config = load_training_config(self.resolve(config["job"]))
        source = self.data_config["source"]
        self.dataset_root = self.resolve(source["root"])
        outcomes_path = source.get("outcomes_path") or Path(source["root"]) / OUTCOMES_RELATIVE_PATH
        self.records = load_episode_records(self.resolve(outcomes_path))
        split = json.loads(self.resolve(self.data_config["split"]["path"]).read_text(encoding="utf-8"))
        dataset_tasks = sorted({str(r["task"]) for r in self.records.values()})
        self.label, tasks = self._select_tasks(config, args, dataset_tasks)
        self.task_names = list((model_config.get("input", {}) or {}).get("task_names") or dataset_tasks)
        sampling = self.data_config.get("sampling", {}) or {}
        self.stride = int(self.data_config["latents"]["anchor_stride"])
        self.horizon = int(sampling.get("action_horizon", 0))
        self.plans = build_population_plans(
            self.records, split["test_episodes"], tasks, self.task_names, anchor_stride=self.stride, horizon=self.horizon,
            policy_prefixes=config["populations"]["policy_prefixes"],
        )
        self.options = AnalysisOptions.from_mapping(config)
        self.temporal = TemporalConfig.from_mapping(config)
        self.cache_dir = self.resolve(self.data_config["latents"]["cache_dir"])
        self.cache_meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.geometry = TokenGeometry.from_meta(self.cache_meta, config.get("tokens"))
        self.stat_seed = self.options.seed
        self.min_humans = int(config["reference"]["min_humans"])
        self.only_frames = None if not getattr(args, "frames", None) else {int(f) for f in args.frames}
        self.matrices_visual = StatStore(self.output / "matrices" / "visual")
        self.matrices_state = StatStore(self.output / "matrices" / "state")

    def frames(self, plan: PopulationPlan) -> list[int]:
        """Timesteps of a task to compute, optionally restricted by ``--frames``."""
        return [t for t in plan.timesteps if self.only_frames is None or t in self.only_frames]

    def store(self, set_name: str, kind: str) -> StatStore:
        """Statistics store of one set and channel kind."""
        return StatStore(self.output / set_name / kind)

    def contexts(self, plan: PopulationPlan) -> list[SetContext]:
        """The ``all`` and ``train`` sets of a task with their rows, keys and halves."""
        out = []
        for name in SETS:
            train = name == "train"
            rollouts, humans = plan.rollouts(train), plan.humans(train)
            success = np.array([plan.success[i] for i in rollouts], dtype=bool)
            tag = () if train else ("all",)
            out.append(SetContext(
                name, rollouts, humans, success,
                permutation_keys(seed_for(self.stat_seed, *tag, "keys", plan.task), self.options.permutations, len(rollouts)),
                task_half_assignment(success, self.options.halves, seed_for(self.stat_seed, *tag, "task-halves", plan.task)),
                np.array([plan.layouts[i] for i in rollouts]), np.array([plan.layouts[i] for i in humans]),
            ))
        return out

    def view(self, set_name: str) -> SetView:
        """The setup seen through one set, so the per-set stages and plots can reuse it."""
        return SetView(self, set_name)


class SetView:
    """The six-task audit's setup interface (stores, plans, geometry) for one set, so its temporal and plot code applies unchanged."""

    def __init__(self, setup: PopulationSetup, set_name: str) -> None:
        self.parent, self.set_name = setup, set_name
        self.output = setup.output / set_name
        self.visual, self.state, self.joint = (StatStore(self.output / k) for k in ("visual", "state", "joint"))
        self.informative = StatStore(self.output / "informative")
        self.plans = [subplan(p, p.rollouts(set_name == "train")) for p in setup.plans]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.parent, name)


def subplan(plan: PopulationPlan, rows: list[int]) -> PopulationPlan:
    """The plan restricted to ``rows``."""
    pick = lambda values: tuple(values[i] for i in rows)  # noqa: E731
    return replace(plan, episodes=pick(plan.episodes), lengths=pick(plan.lengths), success=pick(plan.success),
                   groups=pick(plan.groups), in_train=pick(plan.in_train), layouts=pick(plan.layouts))


@dataclass
class SetFrame:
    """The members of a set that are active at one timestep, as rows of that timestep's distance matrices."""

    context: SetContext
    cols: list[int]
    rows: list[int]
    h_cols: list[int]
    h_rows: list[int]
    success: np.ndarray
    ok: bool
    ref_ok: bool

    @property
    def name(self) -> str:
        """Name of the set."""
        return self.context.name


def frame_sets(setup: PopulationSetup, plan: PopulationPlan, frame: int, contexts: list[SetContext]) -> list[SetFrame]:
    """Each set's active rollouts and humans at ``frame``."""
    row_of = {p: i for i, p in enumerate(plan.active(frame))}
    out = []
    for c in contexts:
        cols = [j for j, p in enumerate(c.rollouts) if p in row_of]
        h_cols = [j for j, p in enumerate(c.humans) if p in row_of]
        success = c.success[cols]
        ok = eligible(success, setup.options.min_per_class)
        out.append(SetFrame(c, cols, [row_of[c.rollouts[j]] for j in cols], h_cols, [row_of[c.humans[j]] for j in h_cols], success,
                            ok, ok and len(h_cols) >= setup.min_humans))
    return out


def meta_arrays(plan: PopulationPlan, frame: int, sf: SetFrame) -> dict[str, np.ndarray]:
    """Episode ids, outcomes and population counts saved next to one set's statistics."""
    c = sf.context
    return {
        "episodes": np.array([plan.episodes[c.rollouts[j]] for j in sf.cols], dtype=np.int64), "success": sf.success,
        "episode_lengths": np.array([plan.lengths[c.rollouts[j]] for j in sf.cols], dtype=np.int64), "timestep": np.array(frame),
        "n_success": np.array(int(sf.success.sum())), "n_failure": np.array(int((~sf.success).sum())), "n_human": np.array(len(sf.h_cols)),
        "human_episodes": np.array([plan.episodes[c.humans[j]] for j in sf.h_cols], dtype=np.int64),
        "eligible": np.array(sf.ok), "ref__eligible": np.array(sf.ref_ok),
    }


def is_fresh(store: StatStore, task: str, frame: int, expected: dict[str, np.ndarray]) -> bool:
    """Whether saved statistics exist for exactly the ``expected`` episodes."""
    if not store.has(task, frame):
        return False
    saved = store.load(task, frame)
    if saved["episodes"].tolist() != expected["episodes"].tolist() or saved["human_episodes"].tolist() != expected["human_episodes"].tolist():
        raise ValueError(f"{store.path(task, frame)} was computed for other episodes; use another output_root or delete it.")
    return True


class Analyzers:
    """The S-vs-F and human-referenced analyzers of every eligible set, fed block by block from one distance tensor."""

    def __init__(self, setup: PopulationSetup, plan: PopulationPlan, frame: int, sets: list[SetFrame], channels: int,
                 device: torch.device, seed_parts: tuple[Any, ...]) -> None:
        self.sets, self.device = sets, device
        self.main: dict[str, ChannelAnalyzer] = {}
        self.ref: dict[str, ReferenceAnalyzer] = {}
        self.hh: dict[str, list[dict[str, np.ndarray]]] = {}
        self.index: dict[str, dict[str, torch.Tensor]] = {}
        o = setup.options
        for sf in sets:
            c = sf.context
            seed = c.seed(setup, *seed_parts, plan.task, frame)
            keys, halves = c.keys[:, sf.cols], c.halves[:, sf.cols]
            scenes = c.scenes_r[sf.cols]
            self.index[sf.name] = {k: torch.as_tensor(v, device=device) for k, v in (("r", sf.rows), ("h", sf.h_rows))}
            if sf.ok:
                self.main[sf.name] = ChannelAnalyzer(sf.success, keys, o, device, scenes=scenes, halves=halves, seed=seed, channels=channels)
            if sf.ref_ok:
                self.ref[sf.name] = ReferenceAnalyzer(
                    sf.success, keys, o, device, humans=len(sf.h_cols), rollout_scenes=scenes, human_scenes=c.scenes_h[sf.h_cols],
                    halves=halves, seed=seed_for(seed, "ref"), channels=channels)
            if len(sf.h_rows) >= 2:
                self.hh[sf.name] = []

    def feed(self, d: torch.Tensor, sl: slice, valid: np.ndarray | None = None) -> None:
        """``d`` is ``[Tc, N, N]`` over all active episodes."""
        for sf in self.sets:
            r, h = self.index[sf.name]["r"], self.index[sf.name]["h"]
            if sf.name in self.main:
                self.main[sf.name].process(d[:, r][:, :, r], sl, valid=valid)
            if sf.name in self.ref:
                self.ref[sf.name].process(d[:, r][:, :, h], sl, valid=valid)
            if sf.name in self.hh:
                self.hh[sf.name].append(human_pair_statistics(d[:, h][:, :, h]))

    def arrays(self, plan: PopulationPlan, frame: int, undefined: np.ndarray | None = None) -> dict[str, dict[str, np.ndarray]]:
        """Primary, reference and human-pair statistics of every set at ``frame``."""
        out: dict[str, dict[str, np.ndarray]] = {}
        for sf in self.sets:
            arrays = meta_arrays(plan, frame, sf)
            groups = [("", self.main.get(sf.name)), ("ref__", self.ref.get(sf.name))]
            for prefix, analyzer in groups:
                if analyzer is None:
                    continue
                for key, value in analyzer.finish().items():
                    if undefined is not None and value.shape[-1] == len(undefined) and not key.endswith("max_abs_z_perm"):
                        value[..., undefined] = np.nan
                    arrays[prefix + key] = value
            if sf.name in self.hh:
                for key in ("mean_hh", "pair_std_hh"):
                    value = np.concatenate([part[key] for part in self.hh[sf.name]])
                    if undefined is not None:
                        value[undefined] = np.nan
                    arrays["hh__" + key] = value
            out[sf.name] = arrays
        return out


# ---- visual -----------------------------------------------------------------------------------


def visual_frame(setup: PopulationSetup, plan: PopulationPlan, frame: int, stack: torch.Tensor, contexts: list[SetContext],
                 device: torch.device, method: str, timings: dict[str, float] | None = None):
    """Token distances of one timestep and the statistics of every set."""
    sets = frame_sets(setup, plan, frame, contexts)
    x = stack.to(device)
    n, k_total, _ = x.shape
    analyzers = Analyzers(setup, plan, frame, sets, k_total, device, ())
    groups = torch.as_tensor(setup.geometry.group_ids(), device=device)
    group_count = len(setup.geometry.cameras) * setup.geometry.temporal
    sums = torch.zeros(group_count, n, n, dtype=torch.float64, device=device)
    generator = torch.Generator().manual_seed(seed_for(setup.stat_seed, plan.task, frame))
    d_cfg = setup.config["distance"]
    worst = 0.0
    for t0 in range(0, k_total, setup.options.token_chunk):
        sl = slice(t0, min(t0 + setup.options.token_chunk, k_total))
        started = time.monotonic()
        d = token_distances(x, sl, method=method)
        error = verification_error(x, sl, d, int(d_cfg["verify_samples"]), generator)
        if error > float(d_cfg["max_relative_error"]) and method == "cdist":
            d = token_distances(x, sl, method="tiled")
            error = verification_error(x, sl, d, int(d_cfg["verify_samples"]), generator)
            method = "tiled"
        if error > float(d_cfg["max_relative_error"]):
            raise RuntimeError(f"Token distances differ from a float64 recomputation by {error:.2e} (relative).")
        worst = max(worst, error)
        sums.index_add_(0, groups[sl], d.double())
        if timings is not None:
            timings["distances"] = timings.get("distances", 0.0) + time.monotonic() - started
        started = time.monotonic()
        analyzers.feed(d, sl)
        if timings is not None:
            timings["statistics"] = timings.get("statistics", 0.0) + time.monotonic() - started
    per_group = torch.bincount(groups.cpu(), minlength=group_count).to(device, torch.float64)
    matrices = {
        "D_groups": (sums / per_group[:, None, None]).float().cpu().numpy(), "D_all": (sums.sum(0) / k_total).float().cpu().numpy(),
        "episodes": np.array([plan.episodes[i] for i in plan.active(frame)], dtype=np.int64),
        "group": np.array([GROUP_CODE[plan.groups[i]] for i in plan.active(frame)], dtype=np.int8),
    }
    return analyzers.arrays(plan, frame), matrices, {"max_relative_error_vs_float64": worst, "method": method}


def visual_method(setup: PopulationSetup) -> str:
    """Distance method of the visual stage (``auto`` means ``cdist``)."""
    method = setup.config["distance"]["method"]
    return "cdist" if method == "auto" else method


def run_visual(setup: PopulationSetup, device: torch.device) -> None:
    """Per-token statistics of every task and timestep not saved yet."""
    cache = setup.open_cache()
    method = visual_method(setup)
    stores = {s: setup.store(s, "visual") for s in SETS}
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool, ThreadPoolExecutor(1) as prefetch:
        for plan in setup.plans:
            contexts = setup.contexts(plan)
            todo = []
            for frame in setup.frames(plan):
                sets = frame_sets(setup, plan, frame, contexts)
                fresh = all(is_fresh(stores[sf.name], plan.task, frame, meta_arrays(plan, frame, sf)) for sf in sets) \
                    and setup.matrices_visual.has(plan.task, frame)
                if fresh:
                    continue
                if not any(sf.ok for sf in sets):
                    for sf in sets:
                        stores[sf.name].save(plan.task, frame, meta_arrays(plan, frame, sf))
                    setup.matrices_visual.save(plan.task, frame, {"episodes": np.array([plan.episodes[i] for i in plan.active(frame)], dtype=np.int64)})
                else:
                    todo.append(frame)
            print(f"[{plan.task}] {len(setup.frames(plan)) - len(todo)}/{len(setup.frames(plan))} timesteps saved, {len(todo)} to compute", flush=True)
            pending = prefetch.submit(load_token_stack, cache, plan, todo[0], pool) if todo else None
            for index, frame in enumerate(todo):
                started = time.monotonic()
                stack = pending.result()
                pending = prefetch.submit(load_token_stack, cache, plan, todo[index + 1], pool) if index + 1 < len(todo) else None
                loaded = time.monotonic()
                arrays, matrices, info = visual_frame(setup, plan, frame, stack, contexts, device, method)
                for name, values in arrays.items():
                    stores[name].save(plan.task, frame, {**values, **{f"info_{k}": np.array(v) for k, v in info.items()}})
                setup.matrices_visual.save(plan.task, frame, matrices)
                print(f"[{plan.task}] frame {frame} N={stack.shape[0]} wait {loaded - started:.1f}s compute {time.monotonic() - loaded:.1f}s", flush=True)
            if device.type == "cuda":
                print(f"[{plan.task}] peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()


# ---- state ------------------------------------------------------------------------------------


def run_state(setup: PopulationSetup, device: torch.device) -> None:
    """Robot-state statistics of every task and timestep, with training-set scales."""
    deltas = [int(d) for d in setup.config["state"]["deltas"]]
    channels = StateChannels(deltas)
    names = channels.names
    out_root = setup.output / "state_meta"
    write_json(out_root / "layout.json", {"channels": channels.units(), "deltas": deltas})
    stores = {s: setup.store(s, "state") for s in SETS}
    for plan in setup.plans:
        contexts = setup.contexts(plan)
        states = load_episode_states(setup.dataset_root, plan.episodes)
        scales_path = out_root / plan.task / "scales.json"
        if not scales_path.is_file():
            train_plan = subplan(plan, plan.rollouts(True))
            write_json(scales_path, state_scales(states, train_plan, channels, device))
        scales = json.loads(scales_path.read_text(encoding="utf-8"))
        written = 0
        for frame in setup.frames(plan):
            sets = frame_sets(setup, plan, frame, contexts)
            if all(is_fresh(stores[sf.name], plan.task, frame, meta_arrays(plan, frame, sf)) for sf in sets) and setup.matrices_state.has(plan.task, frame):
                continue
            active = plan.active(frame)
            if not any(sf.ok for sf in sets):
                for sf in sets:
                    stores[sf.name].save(plan.task, frame, meta_arrays(plan, frame, sf))
                setup.matrices_state.save(plan.task, frame, {"episodes": np.array([plan.episodes[i] for i in active], dtype=np.int64)})
                continue
            now = torch.as_tensor(np.stack([states[plan.episodes[i]][frame] for i in active]), device=device)
            before = {d: torch.as_tensor(np.stack([frame_before(states[plan.episodes[i]], frame, d) for i in active]), device=device) for d in deltas}
            tensor = channels.channels(channels.components(now, before), scales)
            defined = np.array([not (n.startswith("d") and "/" in n and int(n[1 : n.index("/")]) > frame) for n in names])
            analyzers = Analyzers(setup, plan, frame, sets, len(names), device, ("state",))
            analyzers.feed(tensor, slice(0, len(names)), valid=defined)
            for name, arrays in analyzers.arrays(plan, frame, ~defined).items():
                stores[name].save(plan.task, frame, arrays)
            setup.matrices_state.save(plan.task, frame, {
                "episodes": np.array([plan.episodes[i] for i in active], dtype=np.int64),
                "D_vector_proper": tensor[names.index("vector_proper")].float().cpu().numpy(),
                "D_vector_naive": tensor[names.index("vector_naive")].float().cpu().numpy()})
            written += 1
        print(f"[{plan.task}] state statistics saved ({written} timesteps computed)", flush=True)


# ---- joint ------------------------------------------------------------------------------------


def run_joint(setup: PopulationSetup, device: torch.device) -> None:
    """Joint visual and state statistics for every weight ``alpha``."""
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    stores = {s: setup.store(s, "joint") for s in SETS}
    for plan in setup.plans:
        contexts = setup.contexts(plan)
        for frame in setup.frames(plan):
            sets = frame_sets(setup, plan, frame, contexts)
            if all(is_fresh(stores[sf.name], plan.task, frame, meta_arrays(plan, frame, sf)) for sf in sets):
                continue
            if not any(sf.ok for sf in sets) or not (setup.matrices_visual.has(plan.task, frame) and setup.matrices_state.has(plan.task, frame)):
                for sf in sets:
                    stores[sf.name].save(plan.task, frame, meta_arrays(plan, frame, sf))
                continue
            visual, state = setup.matrices_visual.load(plan.task, frame), setup.matrices_state.load(plan.task, frame)
            if visual["episodes"].tolist() != state["episodes"].tolist():
                raise ValueError(f"{plan.task} t{frame}: visual and state matrices belong to other episodes.")
            d_vis, d_state = visual["D_all"].astype(np.float64), state["D_vector_proper"].astype(np.float64)
            np.fill_diagonal(d_vis, 0.0)
            np.fill_diagonal(d_state, 0.0)
            for sf in sets:
                if not sf.ok:
                    stores[sf.name].save(plan.task, frame, meta_arrays(plan, frame, sf))
                    continue
                r = np.asarray(sf.rows)
                mu_v, mu_s = pair_scale(d_vis[np.ix_(r, r)]), pair_scale(d_state[np.ix_(r, r)])
                tensor = torch.as_tensor(np.stack([a * d_vis / mu_v + (1 - a) * d_state / mu_s for a in alphas]), device=device)
                analyzers = Analyzers(setup, plan, frame, [sf], len(alphas), device, ("joint",))
                analyzers.feed(tensor, slice(0, len(alphas)))
                arrays = analyzers.arrays(plan, frame)[sf.name]
                arrays = {(f"complete__{k}" if not k.startswith(("ref__", "hh__")) and k not in META_KEYS and k not in ("eligible",) else k): v
                          for k, v in arrays.items()}
                arrays["alphas"] = np.array(alphas)
                stores[sf.name].save(plan.task, frame, arrays)
        print(f"[{plan.task}] joint statistics saved", flush=True)


# ---- cohorts ----------------------------------------------------------------------------------


def run_cohort(setup: PopulationSetup, device: torch.device) -> None:
    """Statistics of the rollouts still active at each end frame, over every frame up to it."""
    ends = [int(e) for e in setup.config["cohort"]["end_frames"]]
    names = ["visual", "state", "joint"]
    write_json(setup.output / "cohort" / "channels.json", {"end_frames": ends, "channels": names})
    stores = {s: setup.store(s, "cohort") for s in SETS}
    for plan in setup.plans:
        contexts = setup.contexts(plan)
        for frame in setup.frames(plan):
            sets = frame_sets(setup, plan, frame, contexts)
            if all(stores[sf.name].has(plan.task, frame) for sf in sets):
                continue
            ready = setup.matrices_visual.has(plan.task, frame) and setup.matrices_state.has(plan.task, frame)
            visual = setup.matrices_visual.load(plan.task, frame) if ready else None
            state = setup.matrices_state.load(plan.task, frame) if ready else None
            for sf in sets:
                out = meta_arrays(plan, frame, sf)
                for end in ends if ready and sf.ok else []:
                    if frame > end:
                        continue
                    keep = [i for i, j in enumerate(sf.cols) if plan.lengths[sf.context.rollouts[j]] > end]
                    success = sf.success[keep]
                    out[f"end{end}__size"] = np.array(len(keep))
                    if not eligible(success, setup.options.min_per_class):
                        continue
                    r = np.asarray([sf.rows[i] for i in keep])
                    d_v = visual["D_all"].astype(np.float64)[np.ix_(r, r)]
                    d_s = state["D_vector_proper"].astype(np.float64)[np.ix_(r, r)]
                    tensor = torch.as_tensor(np.stack([d_v, d_s, 0.5 * d_v / pair_scale(d_v) + 0.5 * d_s / pair_scale(d_s)]), device=device)
                    analyzer = ChannelAnalyzer(success, sf.context.keys[:, [sf.cols[i] for i in keep]], setup.options, device,
                                               scenes=sf.context.scenes_r[[sf.cols[i] for i in keep]], halves=None,
                                               seed=sf.context.seed(setup, "cohort", plan.task, frame, end), channels=len(names))
                    analyzer.process(tensor, slice(0, len(names)))
                    out.update({f"end{end}__{k}": v for k, v in analyzer.finish().items()})
                    out[f"end{end}__members"] = out["episodes"][keep]
                stores[sf.name].save(plan.task, frame, out)
        print(f"[{plan.task}] cohorts saved", flush=True)


# ---- verify -----------------------------------------------------------------------------------


def compare_previous(setup: PopulationSetup, previous: Path, kind: str, task: str, frame: int, prefix: str = "") -> dict[str, float] | None:
    """Largest relative difference between the ``train`` set and the six-task audit at one timestep."""
    old_store, new_store = StatStore(previous / kind), setup.store("train", kind)
    if not (old_store.has(task, frame) and new_store.has(task, frame)):
        return None
    old, new = old_store.load(task, frame), new_store.load(task, frame)
    if not bool(old["eligible"]):
        return {} if not bool(new["eligible"]) else {"eligibility": 1.0}
    if old["episodes"].tolist() != new["episodes"].tolist():
        return {"episodes": 1.0}
    worst: dict[str, float] = {}
    for key, value in old.items():
        if key.startswith(("D_", "info_")) or key in META_KEYS or key in ("eligible", "alphas") or key.endswith("__episodes"):
            continue
        if f"{prefix}{key}" not in new or new[f"{prefix}{key}"].shape != value.shape or not np.issubdtype(value.dtype, np.floating):
            continue
        a, b = value.astype(np.float64), new[f"{prefix}{key}"].astype(np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            absolute = np.abs(a[ok] - b[ok])
            worst[key] = float(np.max(absolute if key.endswith("p_perm") else absolute / np.maximum(np.abs(a[ok]), 1.0)))
    return worst


def run_verify(setup: PopulationSetup, device: torch.device) -> None:
    """Check that the ``train`` set reproduces the six-task audit and write ``verify.json``."""
    previous = setup.resolve(setup.config.get("previous_root", "outputs/token_divergence"))
    failures: list[str] = []
    report: dict[str, Any] = {"tasks": {}}
    for plan in setup.plans:
        info: dict[str, Any] = {"episodes": len(plan.episodes), "groups": {g: plan.groups.count(g) for g in GROUPS},
                                "train_rollouts": len(plan.rollouts(True)), "all_rollouts": len(plan.rollouts(False)), "speed": speed_summary(plan)}
        for e, g in zip(plan.episodes, plan.groups, strict=True):
            record = setup.records[e]
            if (g == "H") != (record["source"] == "human") or bool(record["success"]) != (g in ("H", "S")):
                failures.append(f"episode {e}: group {g} contradicts its record")
        if (previous / "visual" / plan.task).is_dir():
            deviations: dict[str, float] = {}
            for kind, prefix in (("visual", ""), ("state", ""), ("joint", "complete__")):
                for frame in setup.frames(plan):
                    result = compare_previous(setup, previous, kind, plan.task, frame, "" if kind != "joint" else "")
                    if result is None:
                        continue
                    for k, v in result.items():
                        deviations[f"{kind}/{k}"] = max(deviations.get(f"{kind}/{k}", 0.0), v)
            info["max_deviation_from_previous"] = deviations
            info["previous_compared"] = bool(deviations) or any(setup.store("train", k).frames(plan.task) for k in ("visual", "state"))
            for k, v in deviations.items():
                limit = 5e-3 if k.endswith("p_perm") else 1e-3
                if k.split("/")[1] in ("episodes", "eligibility") or v > limit:
                    failures.append(f"{plan.task} {k}: deviation {v:.3g} from the previous audit")
        report["tasks"][plan.task] = info
    report.update(failures=failures, passed=not failures, populations={g: sum(p.groups.count(g) for p in setup.plans) for g in GROUPS})
    write_json(setup.output / "verify.json", report)
    write_json(setup.output / "episodes.json", [row for plan in setup.plans for row in episode_table(plan)])
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2, default=float))
    if failures:
        raise SystemExit(f"{len(failures)} checks failed; first: {failures[0]}")


# ---- benchmark --------------------------------------------------------------------------------


def run_benchmark(setup: PopulationSetup, device: torch.device, args: argparse.Namespace) -> None:
    """Time one timestep of the visual stage and write ``benchmark.json``."""
    plan = setup.plans[0]
    contexts = setup.contexts(plan)
    cache = setup.open_cache()
    frames = [t for t in setup.frames(plan) if any(sf.ok for sf in frame_sets(setup, plan, t, contexts))]
    frame = args.timestep if args.timestep is not None else max(frames, key=lambda t: len(plan.active(t)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with ThreadPoolExecutor(int(setup.config["distance"]["io_threads"])) as pool:
        started = time.monotonic()
        stack = load_token_stack(cache, plan, frame, pool)
        read = time.monotonic() - started
    timings: dict[str, float] = {}
    started = time.monotonic()
    arrays, matrices, info = visual_frame(setup, plan, frame, stack, contexts, device, visual_method(setup), timings)
    total = time.monotonic() - started
    scratch = StatStore(setup.output / "_benchmark")
    sizes = {name: scratch.save(name, frame, values).stat().st_size for name, values in arrays.items()}
    matrix_size = scratch.save("matrices", frame, matrices).stat().st_size
    for path in (setup.output / "_benchmark").rglob("*.npz"):
        path.unlink()
    for path in sorted((setup.output / "_benchmark").glob("*"), reverse=True):
        path.rmdir()
    (setup.output / "_benchmark").rmdir()
    n_ref = len(plan.active(frame))
    timesteps = [(len(p.active(t))) for p in setup.plans for t in setup.frames(p)]
    estimate = sum(total * (0.2 + 0.8 * (n / n_ref) ** 2) for n in timesteps)
    report = {
        "task": plan.task, "frame": frame, "active_episodes": n_ref, "device": str(device), "read_seconds": read, "frame_seconds": total,
        "seconds_by_part": timings, **info, "bytes_per_timestep": {**sizes, "matrices": matrix_size},
        "timesteps": len(timesteps), "estimated_hours_visual_stage": estimate / 3600,
        "estimated_gib_on_disk": len(timesteps) * (sum(sizes.values()) + matrix_size) / 2**30,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
        "statistics": dict(vars(setup.options)),
    }
    write_json(setup.output / "benchmark.json", report)
    print(json.dumps(report, indent=2, default=float))


# ---- temporal and reference tables --------------------------------------------------------------


def run_temporal(setup: PopulationSetup) -> None:
    """Temporal tables of every set."""
    for name in SETS:
        view = setup.view(name)
        print(f"-- set {name}: S vs F", flush=True)
        write_temporal_tables(view)


def run_reference(setup: PopulationSetup) -> None:
    """Human-referenced temporal tables and human-pair distances of every set."""
    import pandas as pd

    state_names = list(StateChannels([int(d) for d in setup.config["state"]["deltas"]]).names)
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    token_rows = setup.geometry.table()
    cfg: TemporalConfig = setup.temporal
    for name in SETS:
        view = setup.view(name)
        out = view.output / "reference"
        out.mkdir(parents=True, exist_ok=True)
        tables = {"tokens": [], "state": [], "joint": []}
        for plan in setup.plans:
            for kind, store, names, extra in (
                ("tokens", view.visual, [str(r["token"]) for r in token_rows], token_rows),
                ("state", view.state, state_names, None),
                ("joint", view.joint, [f"alpha={a:g}" for a in alphas], None),
            ):
                if not store.frames(plan.task):
                    continue
                series = load_series(store, plan.task)
                if "ref__rel_div_z" not in series.arrays:
                    continue
                tables[kind].append(channel_table(series, names, "ref__", cfg, extra))
                if kind != "tokens":
                    table = long_table(series, names, "ref__")
                    if len(table):
                        table.to_csv(out / f"series_{kind}_{plan.task}.csv", index=False, float_format="%.17g")
                hh = [k for k in series.arrays if k.startswith("hh__")]
                if hh and kind != "tokens":
                    rows = []
                    for t in np.flatnonzero(np.isfinite(series.arrays["hh__mean_hh"]).any(1)):
                        for k, channel in enumerate(names):
                            rows.append({"task": plan.task, "frame": int(series.frames[t]), "channel": channel,
                                         "mean_hh": series.arrays["hh__mean_hh"][t, k], "pair_std_hh": series.arrays["hh__pair_std_hh"][t, k]})
                    pd.DataFrame(rows).to_csv(out / f"human_pairs_{kind}_{plan.task}.csv", index=False, float_format="%.17g")
        for kind, parts in tables.items():
            if parts:
                pd.concat(parts, ignore_index=True).to_csv(out / f"temporal_{kind}_reference.csv", index=False)
                print(f"Wrote {out / f'temporal_{kind}_reference.csv'}", flush=True)


def run_plots(setup: PopulationSetup, args: argparse.Namespace) -> None:
    """Figures of every set."""
    from open_badger.analysis.divergence.plots import make_all_plots

    for name in SETS:
        print(f"-- set {name}", flush=True)
        make_all_plots(setup.view(name), args)


def run_report(setup: PopulationSetup) -> None:
    """The consolidated report."""
    from open_badger.analysis.divergence.report import make_report

    make_report(setup)


# ---- command line -------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``scripts/analyze_all_episode_divergence.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/analysis/divergence.yaml")
    parser.add_argument("--stage", nargs="+", choices=(*STAGES, "all"), help="Stages to run (default: the config's stages).")
    parser.add_argument("--task-set")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--method", choices=("auto", "cdist", "tiled"))
    parser.add_argument("--timestep", type=int, help="Frame for the benchmark.")
    parser.add_argument("--frames", nargs="+", type=int, help="Only these timesteps (smoke runs).")
    parser.add_argument("--output-root", help="Override output_root.")
    parser.add_argument("--only", nargs="+", help="Restrict plots to these kinds.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected stages of the outcome divergence analysis."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.device:
        config["distance"]["device"] = args.device
    if args.method:
        config["distance"]["method"] = args.method
    stages = args.stage or config["stages"]
    stages = list(STAGES) if "all" in stages else stages
    setup = PopulationSetup(config, args)
    device = torch.device(config["distance"]["device"])
    prepare_device(device)
    disable_reduced_precision()
    counts = {g: sum(p.groups.count(g) for p in setup.plans) for g in GROUPS}
    print(f"Task set {setup.label!r}: {[p.task for p in setup.plans]}; episodes {counts} (humans are a separate reference "
          f"population); {setup.geometry.count} tokens per observation; stages {stages}")
    runners = {
        "verify": lambda: run_verify(setup, device),
        "benchmark": lambda: run_benchmark(setup, device, args),
        "visual": lambda: run_visual(setup, device),
        "state": lambda: run_state(setup, device),
        "joint": lambda: run_joint(setup, device),
        "cohort": lambda: run_cohort(setup, device),
        "temporal": lambda: run_temporal(setup),
        "reference": lambda: run_reference(setup),
        "plots": lambda: run_plots(setup, args),
        "report": lambda: run_report(setup),
    }
    for stage in STAGES:
        if stage in stages:
            print(f"== {stage}", flush=True)
            runners[stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
