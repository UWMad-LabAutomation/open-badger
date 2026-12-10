"""Action divergence between successful and failed autonomous GR00T rollouts, and its combination with vision and state.

Builds on scripts/analyze_token_divergence.py: the same training episodes, statistics settings and
permutation keys, and the saved visual (D_all) and state (D_vector_proper) distance matrices of that
audit, which are read and never recomputed. Every stage resumes from its saved files:

  audit        action layout, units, chunk structure, normalisation, commanded vs realised motion
  verify       episode, label, anchor and action alignment against the saved matrices (stops on any mismatch)
  benchmark    time one task and timestep, estimate the full run
  actions      action-only statistics (instantaneous, historical, forward, dynamics) and per-frame matrices
  joint        visual + state + action mixtures with paired incremental statistics
  conditional  action divergence among visually and physically similar episodes
  cohort       fixed episode cohorts across attrition
  temporal     onset tables, headline adjustment, population counts
  plots        figures from saved statistics only

See configs/analysis/action_divergence.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_token_divergence as base  # noqa: E402

from open_badger.analysis import action_audit  # noqa: E402
from open_badger.analysis import action_stats as stats  # noqa: E402
from open_badger.analysis import actions as act  # noqa: E402
from open_badger.analysis.channels import ChannelAnalyzer, seed_for  # noqa: E402
from open_badger.analysis.distances import TaskPlan, write_json  # noqa: E402
from open_badger.analysis.state import load_episode_states  # noqa: E402
from open_badger.analysis.tokens import StatStore, disable_reduced_precision, eligible  # noqa: E402

STAGES = ("audit", "verify", "benchmark", "actions", "joint", "conditional", "cohort", "temporal", "plots")
ACTIVE_FAMILIES = ("base", "inst", "hist", "prev", "prev_cells", "dyn")
FORWARD_FAMILIES = ("base_fwd", "fwd", "fwd_cells", "cumfwd")
HEADLINE = {
    "active": ("base/visual", "base/state", "base/vs", "inst/vector", "inst/vector_arm", "hist/vector", "hist/vector_arm",
               "prev/vector", "prev/vector_arm"),
    "forward": ("base_fwd/visual", "base_fwd/state", "base_fwd/vs", "fwd/vector", "fwd/vector_arm"),
}
BASE_NAMES = ["visual", "state", "vs"]


def deep_update(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = config.pop("base", None)
    if parent:
        merged = yaml.safe_load((REPO_ROOT / parent).read_text(encoding="utf-8"))
        config = deep_update(merged, config)
    return config


class ActionSetup(base.Setup):
    """The previous audit's setup plus the stores of this one."""

    def __init__(self, config: dict[str, Any], args: argparse.Namespace) -> None:
        super().__init__(config, args)
        reuse = self.resolve(config["reuse_root"])
        self.prev_visual, self.prev_state, self.prev_joint = (StatStore(reuse / n) for n in ("visual", "state", "joint"))
        self.audit_dir = self.output / "audit"
        self.act = StatStore(self.output / "actions")
        self.matrices = StatStore(self.output / "matrices")
        self.joint_store = StatStore(self.output / "joint")
        self.cond_store = StatStore(self.output / "conditional")
        self.cohort_store = StatStore(self.output / "cohort")
        self.horizon = int(config["actions"]["horizon"])
        self.deltas = [int(d) for d in config["state"]["deltas"]]
        self.fps = float(json.loads((self.dataset_root / "meta/info.json").read_text())["fps"])
        self.names = act.family_names(self.deltas, self.horizon)
        self.actions: dict[str, dict[int, np.ndarray]] = {}

    def episode_actions(self, plan: TaskPlan) -> dict[int, np.ndarray]:
        if plan.task not in self.actions:
            self.actions[plan.task] = act.load_episode_actions(self.dataset_root, plan.episodes)
        return self.actions[plan.task]

    def scales(self, plan: TaskPlan) -> dict[str, float]:
        """Effective scales: mean pairwise distances, floored so that no component is amplified beyond the arm's quietest one."""
        path = self.output / "actions" / plan.task / "scales.json"
        if not path.is_file():
            raw = action_scales(self, plan)
            write_json(path.with_name("scales_raw.json"), raw)
            write_json(path, floored_scales(raw))
        return json.loads(path.read_text(encoding="utf-8"))


# ---- scales -----------------------------------------------------------------------------------


def action_scales(setup: ActionSetup, plan: TaskPlan) -> dict[str, float]:
    """Label-free mean pairwise distance of every action component over all timesteps of the task's episodes."""
    actions = setup.episode_actions(plan)
    unit = {f"dim/{act.DIM_NAMES[k]}": 1.0 for k in act.ACTIVE_DIMS}
    accumulator = act.ScaleAccumulator.new()
    for frame in plan.timesteps:
        positions = plan.active(frame)
        if len(positions) < 2:
            continue
        w, _ = act.window_array(actions, plan.episodes, plan.lengths, positions, frame, "inst", setup.horizon)
        for name, matrix in act.window_components(torch.as_tensor(w), unit, steps=False, cells=False).items():
            if name.startswith(("dim/", "group/")):
                accumulator.add(name, matrix)
        inputs = act.dynamic_inputs(actions, plan.episodes, plan.lengths, positions, frame, setup.deltas, setup.horizon)
        for name, matrix in act.dynamic_components({k: torch.as_tensor(v) for k, v in inputs.items()}, None).items():
            accumulator.add(name, matrix)
        forward = act.dynamic_inputs(actions, plan.episodes, plan.lengths, positions, frame, setup.deltas, setup.horizon, forward=True)["cumfwd"]
        rows = np.isfinite(forward).all(1)
        if rows.sum() >= 2:
            for name, matrix in act.dynamic_components({"cumfwd": torch.as_tensor(forward[rows])}, None).items():
                accumulator.add(name, matrix)
    return accumulator.result()


def floored_scales(raw: dict[str, float]) -> dict[str, float]:
    """Raise each component's scale to the smallest scale among the arm components of its kind.

    Base and mode commands are almost always near zero, so their mean pairwise distance can be tiny
    or exactly zero and dividing by it would let rare events or noise dominate every aggregate.
    """
    arm_groups = ("eef_position", "eef_rotation", "gripper")
    floors = {"dim/": min(raw[f"dim/{act.DIM_NAMES[k]}"] for k in act.ARM_DIMS)}
    for name in raw:
        if "/" in name and not name.startswith(("dim/", "group/")):
            kind = name.split("/")[0]
            members = [raw[f"{kind}/{g}"] for g in arm_groups if f"{kind}/{g}" in raw]
            floors[f"{kind}/"] = min(members)
    return {name: max(value, next((f for prefix, f in floors.items() if name.startswith(prefix)), 0.0)) for name, value in raw.items()}


# ---- audit ------------------------------------------------------------------------------------


def run_audit(setup: ActionSetup) -> dict[str, Any]:
    pooled: dict[int, np.ndarray] = {}
    for plan in setup.plans:
        pooled.update(setup.episode_actions(plan))
    labeled = {e: n for plan in setup.plans for e, n in zip(plan.episodes, plan.lengths, strict=True)}
    frames = np.concatenate([pooled[e][: labeled[e]] for e in sorted(pooled)])
    split = json.loads(setup.resolve(setup.data_config["split"]["path"]).read_text(encoding="utf-8"))
    states = {}
    for plan in setup.plans:
        states.update(load_episode_states(setup.dataset_root, plan.episodes))
    pool_scales = {plan.task: setup.scales(plan) for plan in setup.plans}
    report = {
        "dimension": act.ACTION_DIM, "layout": action_audit.layout_rows(),
        "source_modality": action_audit.source_modalities(setup.dataset_root),
        "fps": setup.fps, "horizon": setup.horizon, "anchor_stride": setup.stride,
        "pool": action_audit.episode_summary(pooled, setup.records, labeled),
        "dimensions": action_audit.dimension_statistics(frames, split["stats"]["action"]),
        "chunk_structure": action_audit.chunk_structure(pooled, setup.horizon),
        "realized_motion": action_audit.realized_motion(pooled, states),
        "pool_pair_scales": pool_scales,
        "pool_pair_scales_raw": {plan.task: json.loads((setup.output / "actions" / plan.task / "scales_raw.json").read_text()) for plan in setup.plans},
        "normalisation": {
            "critic": "per-dimension (x - q01) / (q99 - q01) * 2 - 1 with q01/q99 from the critic split over all training "
                      "episodes of all 17 tasks including human demonstrations; zero-span dimensions map to 0; no clipping",
            "this_analysis": "raw stored values for per-dimension and group channels; aggregate vectors divide each dimension's "
                             "distance by its label-free mean pairwise distance over the task's analysed episodes",
        },
    }
    setup.audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(setup.audit_dir / "action_audit.json", report)
    print(f"audit written to {setup.audit_dir / 'action_audit.json'}")
    return report


# ---- verify -----------------------------------------------------------------------------------


def check(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def reproduce_previous_joint(setup: ActionSetup, plan: TaskPlan, frame: int, device: torch.device) -> dict[str, float]:
    """Recompute the previous joint statistics from the saved matrices and return the largest deviations."""
    visual, state = setup.prev_visual.load(plan.task, frame), setup.prev_state.load(plan.task, frame)
    previous = setup.prev_joint.load(plan.task, frame)
    positions = np.asarray(plan.active(frame))
    alphas = [float(a) for a in setup.config["joint"]["alphas"]]
    d_vis = visual["D_all"].astype(np.float64)
    d_vis = d_vis / base.pair_scale(visual["D_all"])
    d_state = state["D_vector_proper"].astype(np.float64) / base.pair_scale(state["D_vector_proper"])
    tensor = torch.as_tensor(np.stack([a * d_vis + (1 - a) * d_state for a in alphas]), device=device)
    success = visual["success"].astype(bool)
    analyzer = ChannelAnalyzer(success, setup.keys(plan)[:, positions], setup.options, device, scenes=None, halves=None,
                               seed=seed_for(setup.stat_seed, "joint", plan.task, frame), channels=len(alphas))
    analyzer.process(tensor, slice(0, len(alphas)))
    mine = analyzer.finish()
    worst: dict[str, float] = {}
    for key, value in mine.items():
        saved = previous.get(f"complete__{key}")
        if saved is None or saved.shape != value.shape:
            continue
        finite = np.isfinite(value) & np.isfinite(saved)
        scale = np.maximum(np.abs(saved[finite]), 1e-12)
        worst[key] = float(np.max(np.abs(value[finite] - saved[finite]) / scale)) if finite.any() else 0.0
    return worst


def run_verify(setup: ActionSetup, device: torch.device) -> dict[str, Any]:
    from types import SimpleNamespace as NS

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    from open_badger.data.latents import read_frame_columns
    from open_badger.data.returns import selected_episode_lengths

    failures: list[str] = []
    report: dict[str, Any] = {"tasks": {}}
    meta = LeRobotDatasetMetadata("local", root=setup.dataset_root)
    spans = selected_episode_lengths(NS(meta=meta, episodes=None))
    columns = read_frame_columns(setup.dataset_root, ["action"])["action"]
    check(setup.stride == int(setup.cache_meta["anchor_stride"]), "anchor_stride differs from the latent cache", failures)
    check(setup.horizon == int(setup.cache_meta["horizon"]), "action horizon differs from the latent cache horizon", failures)
    totals = {"episodes": 0, "success": 0, "failure": 0}
    for plan in setup.plans:
        actions = setup.episode_actions(plan)
        info: dict[str, Any] = {"episodes": len(plan.episodes), "success": int(sum(plan.success)), "frames_checked": 0}
        totals["episodes"] += len(plan.episodes)
        totals["success"] += int(sum(plan.success))
        totals["failure"] += len(plan.episodes) - int(sum(plan.success))
        check(plan.timesteps == list(range(0, max(plan.lengths), setup.stride)), f"{plan.task}: timestep grid is not the anchor grid", failures)
        for e, length, success in zip(plan.episodes, plan.lengths, plan.success, strict=True):
            record = setup.records[e]
            check(record["source"] == "rollout" and str(record["policy"]).startswith("gr00t"), f"episode {e}: not a GR00T rollout", failures)
            check(bool(record["success"]) == success, f"episode {e}: outcome differs from the record", failures)
            check(len(actions[e]) == int(record["length"]), f"episode {e}: {len(actions[e])} action rows, record length {record['length']}", failures)
            check(length <= len(actions[e]), f"episode {e}: labeled length exceeds the stored actions", failures)
            start, stored = spans[e]
            check(stored == len(actions[e]) and np.array_equal(columns[start : start + stored], actions[e].astype(np.float32)),
                  f"episode {e}: actions differ from the critic's frame-indexed action column", failures)
            if success:
                check(length == int(record["first_success_frame"]) + 1, f"episode {e}: labeled length is not first success + 1", failures)
        for frame in plan.timesteps:
            positions = plan.active(frame)
            expected = [plan.episodes[i] for i in positions]
            for store, name in ((setup.prev_visual, "visual"), (setup.prev_state, "state")):
                check(store.has(plan.task, frame), f"{plan.task} t{frame}: no previous {name} file", failures)
                if not store.has(plan.task, frame):
                    continue
                saved = store.load(plan.task, frame)
                check(saved["episodes"].tolist() == expected, f"{plan.task} t{frame}: {name} episodes differ", failures)
                check(saved["success"].astype(bool).tolist() == [plan.success[i] for i in positions], f"{plan.task} t{frame}: {name} outcomes differ", failures)
                check(saved["episode_lengths"].tolist() == [plan.lengths[i] for i in positions], f"{plan.task} t{frame}: {name} lengths differ", failures)
                key = "D_all" if name == "visual" else "D_vector_proper"
                if bool(saved["eligible"]):
                    d = saved[key]
                    check(d.shape == (len(positions),) * 2 and np.allclose(d, d.T, atol=1e-6, rtol=0) and np.isfinite(d).all(),
                          f"{plan.task} t{frame}: {key} is not a finite symmetric {len(positions)}x{len(positions)} matrix", failures)
            info["frames_checked"] += 1
        eligible_frames = [t for t in plan.timesteps if setup.prev_joint.has(plan.task, t) and bool(setup.prev_joint.load(plan.task, t)["eligible"])]
        count = int(setup.config["verify"]["frames"])
        sample = [eligible_frames[int(round(i))] for i in np.linspace(0, len(eligible_frames) - 1, count)] if eligible_frames else []
        deviations = {int(t): reproduce_previous_joint(setup, plan, t, device) for t in sample}
        info["recomputed_previous_joint_max_relative_deviation"] = {str(t): max(v.values()) if v else None for t, v in deviations.items()}
        for t, v in deviations.items():
            check(not v or max(v.values()) < 1e-9, f"{plan.task} t{t}: previous joint statistics are not reproduced ({max(v.values()):.2e})", failures)
        report["tasks"][plan.task] = info
    check(totals["episodes"] == 870 and totals["success"] == 427 and totals["failure"] == 443,
          f"expected 870 episodes (427 successes, 443 failures), got {totals}", failures)
    report.update(totals=totals, failures=failures, passed=not failures)
    setup.audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(setup.audit_dir / "alignment.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2, default=float))
    if failures:
        raise SystemExit(f"{len(failures)} alignment checks failed; first: {failures[0]}")
    return report


# ---- per-frame statistics -----------------------------------------------------------------------


class Frame:
    """The active population of one task at one timestep with the previous audit's matrices."""

    def __init__(self, setup: ActionSetup, plan: TaskPlan, frame: int) -> None:
        self.plan, self.frame = plan, frame
        self.positions = plan.active(frame)
        self.success = setup.success(plan, frame)
        self.meta = setup.meta_arrays(plan, frame, self.success)
        self.eligible = eligible(self.success, setup.options.min_per_class)
        if self.eligible:
            visual, state = setup.prev_visual.load(plan.task, frame), setup.prev_state.load(plan.task, frame)
            for saved in (visual, state):
                if saved["episodes"].tolist() != self.meta["episodes"].tolist():
                    raise ValueError(f"{plan.task} t{frame}: saved matrices belong to other episodes; run --stage verify.")
            self.d_visual = visual["D_all"].astype(np.float64)
            self.d_state = state["D_vector_proper"].astype(np.float64)
            np.fill_diagonal(self.d_visual, 0.0)
            np.fill_diagonal(self.d_state, 0.0)


def run_family(setup: ActionSetup, prefix: str, names: list[str], tensor: torch.Tensor, valid: np.ndarray, success: np.ndarray,
               keys: torch.Tensor, halves: np.ndarray | None, scenes: np.ndarray | None, seed: int, device: torch.device,
               arrays: dict[str, np.ndarray]) -> None:
    analyzer = ChannelAnalyzer(success, keys, setup.options, device, scenes=scenes, halves=halves, seed=seed, channels=len(names))
    step = setup.options.token_chunk
    for t0 in range(0, len(names), step):
        sl = slice(t0, min(t0 + step, len(names)))
        analyzer.process(tensor[sl].to(device), sl, valid=valid[sl])
    for key, value in analyzer.finish().items():
        if value.shape[-1] == len(names) and not key.endswith("max_abs_z_perm"):
            value[..., ~valid] = np.nan
        arrays[f"{prefix}__{key}"] = value


def stack_channels(names: list[str], parts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, np.ndarray]:
    reference = next(iter(parts.values()))
    tensor = torch.stack([parts[n] if n in parts else torch.zeros_like(reference) for n in names])
    return tensor, np.array([n in parts for n in names])


def base_channels(d_visual: np.ndarray, d_state: np.ndarray) -> dict[str, torch.Tensor]:
    vs = stats.combine([d_visual, d_state], [0.5, 0.5])
    return {"visual": torch.as_tensor(d_visual), "state": torch.as_tensor(d_state), "vs": torch.as_tensor(vs)}


def headline_null(setup: ActionSetup, population: str, channels: dict[str, torch.Tensor], success: np.ndarray, keys: torch.Tensor,
                  arrays: dict[str, np.ndarray]) -> None:
    names = [n for n in HEADLINE[population] if n in channels]
    stack = torch.stack([channels[n] for n in names])
    for key, value in stats.null_distributions(stack, success, keys, setup.options.permutations).items():
        full = np.full((value.shape[0], len(HEADLINE[population])), np.nan)
        full[:, [HEADLINE[population].index(n) for n in names]] = value
        arrays[f"headline_{population}__{key}"] = full


def action_matrix_set(setup: ActionSetup, comps: dict[str, torch.Tensor], window: str, arrays: dict[str, np.ndarray]) -> None:
    keep = list(setup.config["actions"]["matrices"])
    if window in setup.config["actions"]["group_matrices"]:
        keep += [f"group/{g}" for g in act.GROUP_DIMS]
    for name in keep:
        arrays[f"{window}__{name.replace('/', '_')}"] = comps[name].float().cpu().numpy()


def compute_frame(setup: ActionSetup, plan: TaskPlan, frame: int, device: torch.device, timings: dict[str, float] | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Statistics arrays and retained matrices of one task at one timestep."""
    timings = {} if timings is None else timings
    f = Frame(setup, plan, frame)
    arrays: dict[str, np.ndarray] = dict(f.meta)
    arrays["eligible"] = np.array(f.eligible)
    matrices: dict[str, np.ndarray] = {"episodes": f.meta["episodes"]}
    if not f.eligible:
        return arrays, matrices
    actions = setup.episode_actions(plan)
    scales = setup.scales(plan)
    keys, halves, scenes = setup.keys(plan), setup.halves(plan), setup.scenes(plan)
    h, deltas = setup.horizon, setup.deltas
    seed = seed_for(setup.stat_seed, "joint", plan.task, frame)
    tick = time.monotonic()

    def mark(name: str) -> None:
        nonlocal tick
        timings[name] = timings.get(name, 0.0) + time.monotonic() - tick
        tick = time.monotonic()

    def window(kind: str, rows: list[int] | None = None):
        positions = f.positions if rows is None else [f.positions[i] for i in rows]
        w, valid = act.window_array(actions, plan.episodes, plan.lengths, positions, frame, kind, h)
        return torch.as_tensor(w), valid

    def run(prefix: str, names: list[str], parts: dict[str, torch.Tensor], success: np.ndarray, rows: list[int] | None) -> None:
        tensor, valid = stack_channels(names, parts)
        index = np.arange(len(f.positions)) if rows is None else np.asarray(rows)
        sel = [f.positions[i] for i in index]
        run_family(setup, prefix, names, tensor, valid, success, keys[:, sel], halves[:, sel] if len(halves) else None,
                   None if scenes is None else scenes[sel], seed, device, arrays)
        mark(prefix)

    def population(prefix_set: tuple[str, ...], rows: list[int] | None, success: np.ndarray, parts_by_family: dict[str, dict[str, torch.Tensor]], label: str) -> None:
        for family in prefix_set:
            names = base_family_names(setup, family)
            if parts_by_family.get(family):
                run(family, names, parts_by_family[family], success, rows)
        sel = [f.positions[i] for i in (range(len(f.positions)) if rows is None else rows)]
        headline_parts = {f"{fam}/{n}": v for fam, parts in parts_by_family.items() for n, v in parts.items()}
        headline_null(setup, label, headline_parts, success, keys[:, sel], arrays)
        mark("headline")

    # active population
    parts: dict[str, dict[str, torch.Tensor]] = {"base": base_channels(f.d_visual, f.d_state)}
    inst, _ = window("inst")
    comps = act.window_components(inst, scales, steps=False, cells=False)
    parts["inst"] = comps
    action_matrix_set(setup, comps, "inst", matrices)
    if frame >= h - 1:
        w, _ = window("hist")
        comps = act.window_components(w, scales, steps=True, cells=False)
        parts["hist"] = comps
        action_matrix_set(setup, comps, "hist", matrices)
    if frame >= h:
        w, _ = window("prev")
        comps = act.window_components(w, scales, steps=True, cells=True)
        parts["prev"] = {k: v for k, v in comps.items() if not k.startswith("cell/")}
        parts["prev_cells"] = {k: v for k, v in comps.items() if k.startswith("cell/")}
        action_matrix_set(setup, comps, "prev", matrices)
    dynamic = act.dynamic_inputs(actions, plan.episodes, plan.lengths, f.positions, frame, deltas, h)
    parts["dyn"] = act.dynamic_components({k: torch.as_tensor(v) for k, v in dynamic.items()}, scales)
    mark("build")
    population(tuple(x for x in ACTIVE_FAMILIES if x in parts), None, f.success, parts, "active")

    # forward population: complete forward windows only
    w_all, valid = window("fwd")
    rows = np.flatnonzero(valid).tolist()
    arrays["fwd_n_valid"] = np.array(len(rows))
    arrays["fwd_n_excluded"] = np.array(len(f.positions) - len(rows))
    arrays["fwd__episodes"] = f.meta["episodes"][rows]
    success_f = f.success[rows]
    arrays["fwd_n_success"], arrays["fwd_n_failure"] = np.array(int(success_f.sum())), np.array(int((~success_f).sum()))
    arrays["fwd_eligible"] = np.array(eligible(success_f, setup.options.min_per_class))
    if bool(arrays["fwd_eligible"]):
        ix = np.ix_(rows, rows)
        w_sub = w_all[rows]
        comps = act.window_components(w_sub, scales, steps=True, cells=True)
        forward = act.dynamic_inputs(actions, plan.episodes, plan.lengths, [f.positions[i] for i in rows], frame, deltas, h, forward=True)
        pf: dict[str, dict[str, torch.Tensor]] = {
            "base_fwd": base_channels(f.d_visual[ix], f.d_state[ix]),
            "fwd": {k: v for k, v in comps.items() if not k.startswith("cell/")},
            "fwd_cells": {k: v for k, v in comps.items() if k.startswith("cell/")},
            "cumfwd": act.dynamic_components({k: torch.as_tensor(v) for k, v in forward.items()}, scales),
        }
        action_matrix_set(setup, comps, "fwd", matrices)
        matrices["fwd__episodes"] = arrays["fwd__episodes"]
        mark("build")
        population(FORWARD_FAMILIES, rows, success_f, pf, "forward")
    return arrays, matrices


def base_family_names(setup: ActionSetup, family: str) -> list[str]:
    return BASE_NAMES if family.startswith("base") else setup.names[family]


def run_actions(setup: ActionSetup, device: torch.device) -> None:
    write_json(setup.output / "actions" / "channels.json", {
        **{k: v for k, v in setup.names.items()}, "base": BASE_NAMES, "base_fwd": BASE_NAMES, "headline": HEADLINE,
        "windows": {k: {"first": act.window_bounds(k, 0, setup.horizon)[0], "last": act.window_bounds(k, 0, setup.horizon)[1]} for k in act.WINDOWS},
    })
    for plan in setup.plans:
        setup.scales(plan)
        done = 0
        for frame in plan.timesteps:
            if setup.check_fresh(setup.act, plan, frame):
                done += 1
                continue
            started = time.monotonic()
            arrays, matrices = compute_frame(setup, plan, frame, device)
            setup.act.save(plan.task, frame, arrays)
            setup.matrices.save(plan.task, frame, matrices)
            print(f"[{plan.task}] frame {frame} N={len(arrays['episodes'])} {time.monotonic() - started:.1f}s", flush=True)
        print(f"[{plan.task}] actions: {done} frames were already saved", flush=True)


def run_benchmark(setup: ActionSetup, device: torch.device, args: argparse.Namespace) -> None:
    plan = setup.plans[0]
    frame = base.pick_frame(plan, setup, args.timestep or (setup.config.get("benchmark", {}) or {}).get("timestep"))
    started = time.monotonic()
    scales_time = time.monotonic()
    setup.scales(plan)
    scales_seconds = time.monotonic() - scales_time
    timings: dict[str, float] = {}
    started = time.monotonic()
    arrays, matrices = compute_frame(setup, plan, frame, device, timings)
    total = time.monotonic() - started
    scratch = StatStore(setup.output / "_benchmark")
    stats_bytes = scratch.save(plan.task, frame, arrays).stat().st_size
    matrix_bytes = scratch.save(plan.task + "_m", frame, matrices).stat().st_size
    for path in (setup.output / "_benchmark").rglob("*.npz"):
        path.unlink()
    for path in sorted((setup.output / "_benchmark").glob("*"), reverse=True):
        path.rmdir()
    (setup.output / "_benchmark").rmdir()
    counts = [(p, t, len(p.active(t))) for p in setup.plans for t in p.timesteps]
    n_ref = len(plan.active(frame))
    estimate = sum(total * (0.2 + 0.8 * (n / n_ref) ** 2) for _, _, n in counts)
    report = {
        "task": plan.task, "frame": frame, "episodes": n_ref, "device": str(device), "threads": torch.get_num_threads(),
        "scales_seconds_for_task": scales_seconds, "frame_seconds": total, "seconds_by_part": timings,
        "statistics_bytes_per_frame": stats_bytes, "matrix_bytes_per_frame": matrix_bytes,
        "timesteps_all_selected_tasks": len(counts),
        "estimated_hours_actions_stage": estimate / 3600,
        "estimated_gib_on_disk": len(counts) * (stats_bytes + matrix_bytes) / 2**30,
        "statistics": {k: v for k, v in vars(setup.options).items()},
    }
    write_json(setup.output / "benchmark.json", report)
    print(json.dumps(report, indent=2, default=float))


# ---- joint ------------------------------------------------------------------------------------


def load_frame_matrices(setup: ActionSetup, plan: TaskPlan, frame: int, f: Frame):
    if not setup.matrices.has(plan.task, frame):
        return None
    saved = setup.matrices.load(plan.task, frame)
    if saved["episodes"].tolist() != f.meta["episodes"].tolist():
        raise ValueError(f"{plan.task} t{frame}: saved action matrices belong to other episodes; rerun the actions stage.")
    return saved


def population_rows(saved: dict[str, np.ndarray], f: Frame, window: str) -> np.ndarray | None:
    """Positions (within the active population) of the episodes a window is defined for."""
    if window != "fwd":
        return np.arange(len(f.positions)) if f"{window}__vector" in saved else None
    if "fwd__episodes" not in saved or "fwd__vector" not in saved:
        return None
    index = {e: i for i, e in enumerate(f.meta["episodes"].tolist())}
    return np.array([index[e] for e in saved["fwd__episodes"].tolist()])


def run_joint(setup: ActionSetup, device: torch.device) -> None:
    grid = stats.weight_grid(float(setup.config["joint"]["weight_step"]))
    names = [stats.weight_name(w) for w in grid]
    baseline = names.index(stats.weight_name(setup.config["joint"]["baseline"]))
    write_json(setup.output / "joint" / "channels.json", {"weights": grid, "names": names, "baseline": baseline, "actions": setup.config["joint"]["actions"]})
    options = setup.options
    for plan in setup.plans:
        keys, halves = setup.keys(plan), setup.halves(plan)
        for frame in plan.timesteps:
            if setup.joint_store.has(plan.task, frame):
                continue
            f = Frame(setup, plan, frame)
            saved = load_frame_matrices(setup, plan, frame, f) if f.eligible else None
            out = dict(f.meta)
            out["eligible"] = np.array(f.eligible and saved is not None)
            if saved is not None:
                for spec in setup.config["joint"]["actions"]:
                    window, kind = spec.split(".")
                    rows = population_rows(saved, f, window)
                    if rows is None:
                        continue
                    success = f.success[rows]
                    if not eligible(success, options.min_per_class):
                        continue
                    ix = np.ix_(rows, rows)
                    d_a = saved[f"{window}__{kind}"].astype(np.float64)
                    tensor = torch.as_tensor(np.stack([stats.combine([f.d_visual[ix], f.d_state[ix], d_a], w) for w in grid]))
                    sel = [f.positions[i] for i in rows]
                    seed = seed_for(setup.stat_seed, "joint-action", plan.task, frame, window)
                    family = f"joint_{window}_{kind}"
                    run_family(setup, family, names, tensor, np.ones(len(names), dtype=bool), success, keys[:, sel], halves[:, sel], None, seed, device, out)
                    for key, value in stats.paired_deltas(
                        tensor.to(device), success, keys[:, sel], baseline, bootstrap=options.bootstrap, permutations=options.permutations,
                        ci_level=options.ci_level, seed=seed_for(seed, "paired")).items():
                        out[f"{family}__{key}"] = value
                    out[f"{family}__rows"] = rows
            setup.joint_store.save(plan.task, frame, out)
        print(f"[{plan.task}] joint statistics saved", flush=True)


# ---- conditional ------------------------------------------------------------------------------


def run_conditional(setup: ActionSetup, device: torch.device) -> None:
    cfg = setup.config["conditional"]
    options = setup.options
    scopes = ["all", "layout"]
    combos = stats.combos(cfg["bases"], cfg["actions"], cfg["ks"], scopes)
    local = [(b, a, int(k), int(m)) for b in cfg["bases"] for a in cfg["actions"] for k, m in cfg["local"]]
    write_json(setup.output / "conditional" / "channels.json", {"combos": combos, "local": [dict(base=b, action=a, k=k, take=m) for b, a, k, m in local]})
    for plan in setup.plans:
        keys, scenes = setup.keys(plan), setup.scenes(plan)
        for frame in plan.timesteps:
            if setup.cond_store.has(plan.task, frame):
                continue
            f = Frame(setup, plan, frame)
            saved = load_frame_matrices(setup, plan, frame, f) if f.eligible else None
            out = dict(f.meta)
            out["eligible"] = np.array(f.eligible and saved is not None)
            if saved is not None:
                seed = seed_for(setup.stat_seed, "conditional", plan.task, frame)
                rows_for = {a: population_rows(saved, f, a.split(".")[0]) for a in cfg["actions"]}
                results, local_results = [], []
                for combo in combos:
                    results.append(conditional_combo(setup, f, saved, rows_for, combo, keys, scenes, seed))
                for base_name, action_spec, k, m in local:
                    local_results.append(local_combo(setup, f, saved, rows_for, base_name, action_spec, k, m, keys, seed))
                put_stacked(out, "cond", results)
                put_stacked(out, "local", local_results)
                maxima = [r["relative_gap_null_z"] for r in results if "relative_gap_null_z" in r and np.isfinite(r["relative_gap_null_z"]).all()]
                if maxima:
                    out["cond__max_abs_z_perm"] = np.abs(np.stack(maxima, 1)).max(1)
            setup.cond_store.save(plan.task, frame, out)
        print(f"[{plan.task}] conditional statistics saved", flush=True)


def put_stacked(out: dict[str, np.ndarray], prefix: str, results: list[dict[str, np.ndarray]]) -> None:
    keys = sorted({k for r in results for k in r if k != "relative_gap_null_z"})
    for key in keys:
        shape = next(np.shape(r[key]) for r in results if key in r)
        out[f"{prefix}__{key}"] = np.stack([np.asarray(r.get(key, np.full(shape, np.nan))).reshape(shape) for r in results])


def matrices_for(f: Frame, saved: dict[str, np.ndarray], rows: np.ndarray, base_name: str, action_spec: str) -> tuple[np.ndarray, np.ndarray]:
    ix = np.ix_(rows, rows)
    window, kind = action_spec.split(".")
    d_a = saved[f"{window}__{kind}"].astype(np.float64)
    if base_name == "vs":
        d_b = stats.combine([f.d_visual[ix], f.d_state[ix]], [0.5, 0.5])
    else:
        d_b = (f.d_visual if base_name == "visual" else f.d_state)[ix].astype(np.float64)
    return d_b, d_a


def conditional_combo(setup: ActionSetup, f: Frame, saved, rows_for, combo, keys, scenes, seed) -> dict[str, np.ndarray]:
    cfg, options = setup.config["conditional"], setup.options
    rows = rows_for[combo["action"]]
    if rows is None:
        return {}
    success = f.success[rows]
    sel = [f.positions[i] for i in rows]
    if not eligible(success, options.min_per_class):
        return {}
    d_b, d_a = matrices_for(f, saved, rows, combo["base"], combo["action"])
    allowed = None
    if combo["scope"] == "layout":
        if scenes is None:
            return {}
        allowed = stats.layout_allowed(scenes[sel])
    query, neighbor = stats.nearest_neighbors(d_b, int(combo["k"]), allowed)
    if len(query) == 0:
        return {}
    same = success[query] == success[neighbor]
    if combo["scope"] == "layout" and min(int(same.sum()), int((~same).sum())) < options.min_scene_pairs:
        return {"pairs_all": np.array(len(query)), "pairs_opposite": np.array(int((~same).sum())), "pairs_same": np.array(int(same.sum()))}
    out = stats.conditional_statistics(
        d_a, d_b, query, neighbor, success, keys[:, sel], n_bins=int(cfg["bins"]), bootstrap=options.bootstrap,
        permutations=options.permutations, ci_level=options.ci_level, seed=seed_for(seed, *combo.values()))
    out["pairs_all"] = np.array(len(query))
    out["population"] = np.array(len(rows))
    return out


def local_combo(setup: ActionSetup, f: Frame, saved, rows_for, base_name, action_spec, k, m, keys, seed) -> dict[str, np.ndarray]:
    options = setup.options
    rows = rows_for[action_spec]
    if rows is None:
        return {}
    success = f.success[rows]
    if not eligible(success, options.min_per_class) or len(rows) <= k:
        return {}
    d_b, d_a = matrices_for(f, saved, rows, base_name, action_spec)
    sel = [f.positions[i] for i in rows]
    return stats.local_gain(d_b, d_a, k, m, success, keys[:, sel], bootstrap=options.bootstrap, permutations=options.permutations,
                            ci_level=options.ci_level, seed=seed_for(seed, "local", base_name, action_spec, k, m))


# ---- cohorts ------------------------------------------------------------------------------------

COHORT_CHANNELS = {
    "main": ["visual", "state", "vs", "inst", "joint3_inst", "hist", "joint3_hist", "prev", "joint3_prev"],
    "fwd": ["visual", "state", "vs", "fwd", "joint3_fwd"],
}


def run_cohort(setup: ActionSetup, device: torch.device) -> None:
    ends = [int(e) for e in setup.config["cohort"]["end_frames"]]
    options = setup.options
    write_json(setup.output / "cohort" / "channels.json", {"end_frames": ends, "channels": COHORT_CHANNELS})
    for plan in setup.plans:
        keys = setup.keys(plan)
        for frame in plan.timesteps:
            if setup.cohort_store.has(plan.task, frame):
                continue
            f = Frame(setup, plan, frame)
            saved = load_frame_matrices(setup, plan, frame, f) if f.eligible else None
            out = dict(f.meta)
            out["eligible"] = np.array(f.eligible and saved is not None)
            for end in ends if saved is not None else []:
                if frame > end:
                    continue
                members = [i for i, p in enumerate(f.positions) if plan.lengths[p] > end]
                out[f"end{end}__size"] = np.array(len(members))
                forward_rows = population_rows(saved, f, "fwd")
                for label, names in COHORT_CHANNELS.items():
                    rows = members
                    if label == "fwd":
                        rows = [r for r in members if forward_rows is not None and r in set(forward_rows.tolist())]
                    if len(rows) < 2 or not eligible(f.success[rows], options.min_per_class):
                        continue
                    ix = np.ix_(rows, rows)
                    channels = base_channels(f.d_visual[ix], f.d_state[ix])
                    for window in (w for w in ("inst", "hist", "prev", "fwd") if w in names):
                        if f"{window}__vector" not in saved:
                            continue
                        source = saved[f"{window}__vector"].astype(np.float64)
                        if window == "fwd":
                            where = {r: i for i, r in enumerate(forward_rows.tolist())}
                            source = source[np.ix_([where[r] for r in rows], [where[r] for r in rows])]
                        else:
                            source = source[ix]
                        channels[window] = torch.as_tensor(source)
                        channels[f"joint3_{window}"] = torch.as_tensor(stats.combine([f.d_visual[ix], f.d_state[ix], source], [1 / 3] * 3))
                    tensor, valid = stack_channels(names, channels)
                    sel = [f.positions[i] for i in rows]
                    prefix = f"end{end}_{label}"
                    run_family(setup, prefix, names, tensor, valid, f.success[rows], keys[:, sel], None, None,
                               seed_for(setup.stat_seed, "cohort", plan.task, frame, end, label), device, out)
                    out[f"{prefix}__members"] = f.meta["episodes"][rows]
            setup.cohort_store.save(plan.task, frame, out)
        print(f"[{plan.task}] cohorts saved", flush=True)


# ---- command line -------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/analysis/action_divergence.yaml")
    parser.add_argument("--stage", nargs="+", choices=(*STAGES, "all"))
    parser.add_argument("--task-set")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--timestep", type=int)
    parser.add_argument("--only", nargs="+", help="Restrict plots to these kinds (see plots.kinds).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.device:
        config["distance"]["device"] = args.device
    stages = args.stage or config["stages"]
    stages = list(STAGES) if "all" in stages else stages
    setup = ActionSetup(config, args)
    device = torch.device(config["distance"]["device"])
    base.prepare_device(device)
    disable_reduced_precision()
    print(f"Task set {setup.label!r}: {[p.task for p in setup.plans]}; {sum(len(p.episodes) for p in setup.plans)} "
          f"GR00T rollout training episodes; stages {stages}")
    runners = {
        "audit": lambda: run_audit(setup),
        "verify": lambda: run_verify(setup, device),
        "benchmark": lambda: run_benchmark(setup, device, args),
        "actions": lambda: run_actions(setup, device),
        "joint": lambda: run_joint(setup, device),
        "conditional": lambda: run_conditional(setup, device),
        "cohort": lambda: run_cohort(setup, device),
        "temporal": lambda: __import__("open_badger.analysis.action_tables", fromlist=["x"]).make_tables(setup),
        "plots": lambda: __import__("open_badger.analysis.action_plots", fromlist=["x"]).make_plots(setup, args),
    }
    for stage in STAGES:
        if stage in stages:
            print(f"== {stage}", flush=True)
            runners[stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
