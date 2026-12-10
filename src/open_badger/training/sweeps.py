"""Planning for sequential critic sweeps: nested episode subsets, task sets, budgets and job files.

A sweep config (``configs/sweeps/*.yaml``) names a base training job, the settings every experiment
shares, and the experiments of each sweep. Planning reads only the episode outcomes file and the
composed job config; it never touches the latent cache or a GPU. Each experiment resolves to a
generated job YAML that the ordinary ``scripts/train.py`` runs, so subsets are expressed as
``data.overrides`` episode lists and nothing is copied.

Subsets are deterministic and nested. Episodes of a stratum are ranked by a hash of
``(seed, episode)`` and given the systematic-sampling key ``(rank + offset) / stratum_size``;
sorting every stratum's keys together gives one global order in which each prefix is
proportionally stratified (within one episode per stratum) and every smaller prefix is contained
in each larger one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from open_badger.config import _deep_merge, load_training_config
from open_badger.data.provenance import excluded_episodes
from open_badger.data.returns import OUTCOMES_RELATIVE_PATH, load_episode_records

DATASET_SIZE = "dataset_size"
TASK_DIVERSITY = "task_diversity"
SWEEP_TYPES = (DATASET_SIZE, TASK_DIVERSITY)


def _score(seed: int, *parts: Any) -> float:
    digest = hashlib.sha256(":".join(str(part) for part in (seed, *parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def nested_order(
    episodes: Sequence[int], stratum: Callable[[int], Any], seed: int
) -> list[int]:
    """Order ``episodes`` so every prefix is stratified by ``stratum`` and prefixes nest."""
    groups: dict[Any, list[int]] = defaultdict(list)
    for episode in sorted(set(episodes)):
        groups[stratum(episode)].append(episode)
    keyed: list[tuple[float, str, int]] = []
    for key in sorted(groups, key=str):
        members = sorted(groups[key], key=lambda e: (_score(seed, "episode", e), e))
        offset = _score(seed, "stratum", key)
        size = len(members)
        keyed.extend(((i + offset) / size, str(key), e) for i, e in enumerate(members))
    keyed.sort()
    return [episode for _, _, episode in keyed]


def subset_size(fraction: float, total: int) -> int:
    """Number of episodes in a ``fraction`` subset of ``total``, at least one."""
    if not 0 < fraction <= 1:
        raise ValueError(f"Dataset fraction {fraction} must be in (0, 1].")
    return max(1, int(fraction * total + 0.5))


def allocate_equally(total: int, availability: Sequence[int]) -> list[int] | None:
    """Split ``total`` over tasks as evenly as possible (extras to the leading tasks).

    Returns ``None`` when a task cannot supply its share.
    """
    base, extra = divmod(total, len(availability))
    quotas = [base + (1 if i < extra else 0) for i in range(len(availability))]
    return quotas if all(q <= a for q, a in zip(quotas, availability)) else None


def largest_feasible_budget(availability: Sequence[int]) -> int:
    """Largest episode total that can be split equally over tasks with these availabilities."""
    for total in range(len(availability) * (min(availability) + 1), 0, -1):
        if allocate_equally(total, availability) is not None:
            return total
    return 0


def labeled_length(record: Mapping[str, Any]) -> int:
    """Frames that receive return labels: successes end at their first success frame."""
    first_success = record.get("first_success_frame")
    if record["success"] and first_success is not None:
        return int(first_success) + 1
    return int(record["length"])


def anchor_count(record: Mapping[str, Any], anchor_stride: int) -> int:
    """Number of anchors of an episode record at ``anchor_stride``."""
    return -(-labeled_length(record) // anchor_stride)


def _set_path(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    for key in parents:
        mapping = mapping.setdefault(key, {})
    mapping[leaf] = value


def _get_path(mapping: Mapping[str, Any], dotted: str) -> Any:
    for key in dotted.split("."):
        if not isinstance(mapping, Mapping) or key not in mapping:
            raise KeyError(dotted)
        mapping = mapping[key]
    return mapping


@dataclass
class ExperimentPlan:
    """One planned experiment: its episodes, counts, schedule and generated job."""
    id: str
    sweep: str
    sweep_type: str
    parameter: dict[str, Any]
    tasks: list[str]
    train_episodes: list[int]
    validation_episodes: list[int]
    train_anchors: int
    validation_anchors: int
    train_labeled_frames: int
    per_task_train_episodes: dict[str, int]
    per_task_train_anchors: dict[str, int]
    train_success_rate: float
    max_stratum_deviation: float | None
    batches_per_epoch: int
    updates: int
    warmup_steps: int
    validation_every: int
    checkpoint_every: int
    support_width: float
    job: dict[str, Any] = field(repr=False)

    def manifest(self) -> dict[str, Any]:
        """Episode lists and counts written to the experiment's manifest."""
        summary = {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("job", "train_episodes", "validation_episodes")
        }
        return {
            **summary,
            "num_train_episodes": len(self.train_episodes),
            "num_validation_episodes": len(self.validation_episodes),
            "train_episodes": self.train_episodes,
            "validation_episodes": self.validation_episodes,
        }


@dataclass
class SweepPlan:
    """Every experiment of a sweep config and where they write."""
    name: str
    output_root: Path
    experiments: list[ExperimentPlan]
    notes: list[str]
    config: dict[str, Any]

    def select(self, sweeps: Sequence[str] | None = None, ids: Sequence[str] | None = None):
        """Experiments of the named sweeps or ids; raises for an unknown id."""
        if ids:
            known = {e.id: e for e in self.experiments}
            missing = [i for i in ids if i not in known]
            if missing:
                raise KeyError(f"Unknown experiment id(s) {missing}; available: {sorted(known)}.")
            return [known[i] for i in dict.fromkeys(ids)]
        if not sweeps or "all" in sweeps:
            return list(self.experiments)
        wanted = {s.lower() for s in sweeps}
        chosen = [e for e in self.experiments if e.sweep.lower() in wanted]
        if not chosen:
            raise KeyError(f"No sweep matches {list(sweeps)}.")
        return chosen


def load_sweep_config(path: str | Path) -> dict[str, Any]:
    """Sweep settings from a YAML file."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise ValueError(f"{path} must contain a mapping.")
    for key in ("name", "output_root", "base_job", "sweeps"):
        if key not in config:
            raise ValueError(f"Sweep config is missing {key!r}.")
    ids: list[str] = []
    for key, sweep in config["sweeps"].items():
        if sweep.get("type") not in SWEEP_TYPES:
            raise ValueError(f"Sweep {key!r} needs type in {SWEEP_TYPES}.")
        ids.extend(str(e["id"]) for e in sweep["experiments"])
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(f"Experiment ids must be unique: {duplicates}.")
    return dict(config)


def dump_yaml(path: Path, document: Mapping[str, Any]) -> None:
    """Write ``document`` as YAML, keeping key order."""
    path.write_text(
        yaml.safe_dump(dict(document), sort_keys=False, default_flow_style=None, width=100000),
        encoding="utf-8",
    )


class _Context:
    """Everything the experiments of one sweep config share."""

    def __init__(self, config: Mapping[str, Any], repo_root: Path) -> None:
        self.config = config
        self.repo_root = repo_root
        self.base_job_path = (repo_root / config["base_job"]).resolve()
        self.base_job = yaml.safe_load(self.base_job_path.read_text(encoding="utf-8"))
        self.seed = int(config.get("seed", 0))
        self.subset_seed = int(config.get("subset_seed", 0))
        shared = config.get("shared", {}) or {}
        self.shared_model = shared.get("model", {}) or {}
        self.shared_data = shared.get("data", {}) or {}
        schedule = config.get("schedule", {}) or {}
        self.warmup_fraction = float(schedule.get("warmup_fraction", 0.05))
        self.validations_per_run = int(schedule.get("validations_per_run", 12))
        self.checkpoints_per_run = int(schedule.get("checkpoints_per_run", 10))
        self.keep_last_n = int(schedule.get("keep_last_n", 2))
        self.require = config.get("require", {}) or {}

        # Compose once without episode overrides to learn paths, stride and the shared settings.
        model_config, data_config = self.compose({}, {}, None)
        source = data_config["source"]
        root = Path(source["root"])
        outcomes_path = source.get("outcomes_path") or root / OUTCOMES_RELATIVE_PATH
        self.records = load_episode_records(self._resolve(outcomes_path))
        split_path = (data_config.get("split") or {}).get("path")
        if not split_path:
            raise ValueError("The base job's data config must define split.path (the fixed test split).")
        split = json.loads(self._resolve(split_path).read_text(encoding="utf-8"))
        self.test_episodes = {int(e) for e in split["test_episodes"]}
        self.anchor_stride = int(data_config["latents"]["anchor_stride"])
        self.tasks = sorted({str(r["task"]) for r in self.records.values()})
        excluded = excluded_episodes(self.records, data_config.get("source_filter"), self.records)
        self.train_pool = sorted(
            e for e, r in self.records.items()
            if r["split"] == "train" and e not in self.test_episodes and e not in excluded
        )
        self.valid_pool = sorted(
            e for e, r in self.records.items()
            if r["split"] == "valid" and e not in self.test_episodes and e not in excluded
        )
        if not self.train_pool or not self.valid_pool:
            raise ValueError("The outcomes file needs train and valid split episodes.")
        self._check_requirements(model_config)

    def _resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.repo_root / path

    def _check_requirements(self, model_config: Mapping[str, Any]) -> None:
        wrong = {}
        for dotted, expected in self.require.items():
            try:
                actual = _get_path(model_config, dotted)
            except KeyError:
                actual = "<missing>"
            if actual != expected:
                wrong[dotted] = {"expected": expected, "actual": actual}
        if wrong:
            raise ValueError(f"The composed job does not satisfy the sweep's `require` block: {wrong}.")

    def compose(
        self,
        experiment_model: Mapping[str, Any],
        experiment_data: Mapping[str, Any],
        derived: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The model and data configs ``scripts/train.py`` would resolve for these overrides."""
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "job.yaml"
            dump_yaml(path, self.job(experiment_model, experiment_data, derived))
            return load_training_config(path)

    def job(
        self,
        experiment_model: Mapping[str, Any],
        experiment_data: Mapping[str, Any],
        derived: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """A self-contained job document: the base job plus shared, experiment and derived overrides."""
        job = copy.deepcopy(self.base_job)
        model_section = job["model"]
        data_section = job["data"]
        model_section["config"] = str((self.base_job_path.parent / model_section["config"]).resolve())
        data_section["config"] = str((self.base_job_path.parent / data_section["config"]).resolve())
        model_overrides = _deep_merge(model_section.get("overrides") or {}, self.shared_model)
        model_overrides = _deep_merge(model_overrides, experiment_model)
        _set_path(model_overrides, "training.seed", self.seed)
        if derived:
            model_overrides = _deep_merge(model_overrides, derived.get("model", {}))
        data_overrides = _deep_merge(data_section.get("overrides") or {}, self.shared_data)
        data_overrides = _deep_merge(data_overrides, experiment_data)
        if derived:
            data_overrides = _deep_merge(data_overrides, derived.get("data", {}))
        model_section["overrides"] = model_overrides
        data_section["overrides"] = data_overrides
        return job


def build_plan(config_path: str | Path, repo_root: str | Path) -> SweepPlan:
    """Plan every experiment of a sweep config, checking each composed job against the ``require`` block."""
    repo_root = Path(repo_root).resolve()
    config = load_sweep_config(config_path)
    context = _Context(config, repo_root)
    notes: list[str] = []
    experiments: list[ExperimentPlan] = []
    for key, sweep in config["sweeps"].items():
        if sweep["type"] == DATASET_SIZE:
            experiments.extend(_plan_dataset_size(context, str(key), sweep))
        else:
            planned, sweep_notes = _plan_task_diversity(context, str(key), sweep)
            experiments.extend(planned)
            notes.extend(sweep_notes)
    return SweepPlan(
        name=str(config["name"]),
        output_root=context._resolve(config["output_root"]),
        experiments=experiments,
        notes=notes,
        config=config,
    )


def _finish(
    context: _Context,
    *,
    experiment: Mapping[str, Any],
    key: str,
    sweep_type: str,
    parameter: dict[str, Any],
    train: Sequence[int],
    validation: Sequence[int],
    deviation: float | None,
) -> ExperimentPlan:
    records = context.records
    stride = context.anchor_stride
    train, validation = sorted(train), sorted(validation)
    overlap = (set(train) & set(validation)) | ((set(train) | set(validation)) & context.test_episodes)
    if overlap:
        raise ValueError(f"{experiment['id']}: train, validation and test episodes overlap: {sorted(overlap)[:5]}.")
    per_task_episodes: Counter[str] = Counter()
    per_task_anchors: Counter[str] = Counter()
    for episode in train:
        per_task_episodes[records[episode]["task"]] += 1
        per_task_anchors[records[episode]["task"]] += anchor_count(records[episode], stride)
    train_anchors = sum(per_task_anchors.values())
    validation_anchors = sum(anchor_count(records[e], stride) for e in validation)
    labeled_frames = sum(labeled_length(records[e]) for e in train)
    success_rate = sum(bool(records[e]["success"]) for e in train) / len(train)

    experiment_model = (experiment.get("overrides") or {}).get("model", {}) or {}
    experiment_data = (experiment.get("overrides") or {}).get("data", {}) or {}
    experiment_data = _deep_merge(
        experiment_data,
        {
            "source": {"episodes": sorted(set(train) | set(validation))},
            "validation": {"episodes": validation},
        },
    )
    model_config, data_config = context.compose(experiment_model, experiment_data, None)
    context._check_requirements(model_config)
    training = model_config.get("training", {}) or {}
    batch_size = int(data_config["loader"]["batch_size"])
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    epochs = float(training["epochs"])
    batches = math.ceil(train_anchors / batch_size)
    updates = math.ceil(epochs * batches / accumulation)
    warmup = max(1, round(context.warmup_fraction * updates))
    validation_every = max(1, round(updates / context.validations_per_run))
    checkpoint_every = max(1, math.ceil(updates / context.checkpoints_per_run))
    derived = {
        "model": {
            "training": {
                "validation": {"every_steps": validation_every},
                "checkpointing": {
                    "save_every_steps": checkpoint_every,
                    "keep_last_n": context.keep_last_n,
                },
            },
            "finetuning": {"scheduler": {"warmup_steps": warmup}},
        }
    }
    value = model_config.get("value") or {}
    support = float(value["max_episode_length"]) * float(value.get("step_penalty", 1.0)) + float(
        value["failure_penalty"]
    )
    job = context.job(experiment_model, experiment_data, derived)
    return ExperimentPlan(
        id=str(experiment["id"]),
        sweep=key,
        sweep_type=sweep_type,
        parameter=parameter,
        tasks=sorted(per_task_episodes),
        train_episodes=train,
        validation_episodes=validation,
        train_anchors=train_anchors,
        validation_anchors=validation_anchors,
        train_labeled_frames=labeled_frames,
        per_task_train_episodes=dict(sorted(per_task_episodes.items())),
        per_task_train_anchors=dict(sorted(per_task_anchors.items())),
        train_success_rate=success_rate,
        max_stratum_deviation=deviation,
        batches_per_epoch=batches,
        updates=updates,
        warmup_steps=warmup,
        validation_every=validation_every,
        checkpoint_every=checkpoint_every,
        support_width=support,
        job=job,
    )


def _stratum(context: _Context) -> Callable[[int], tuple[str, bool]]:
    return lambda e: (str(context.records[e]["task"]), bool(context.records[e]["success"]))


def _stratum_deviation(context: _Context, pool: Sequence[int], chosen: Sequence[int]) -> float:
    """Largest gap, in episodes, between a stratum's share of ``chosen`` and its proportional share."""
    stratum = _stratum(context)
    pool_counts = Counter(stratum(e) for e in pool)
    chosen_counts = Counter(stratum(e) for e in chosen)
    scale = len(chosen) / len(pool)
    return max(abs(chosen_counts[k] - n * scale) for k, n in pool_counts.items())


def _plan_dataset_size(context: _Context, key: str, sweep: Mapping[str, Any]) -> list[ExperimentPlan]:
    order = nested_order(context.train_pool, _stratum(context), context.subset_seed)
    plans = []
    for experiment in sweep["experiments"]:
        fraction = float(experiment["fraction"])
        chosen = order[: subset_size(fraction, len(order))]
        plans.append(
            _finish(
                context,
                experiment=experiment,
                key=key,
                sweep_type=DATASET_SIZE,
                parameter={"fraction": fraction},
                train=chosen,
                validation=context.valid_pool,
                deviation=_stratum_deviation(context, context.train_pool, chosen),
            )
        )
    return plans


def task_selection(
    context: _Context, sweep: Mapping[str, Any]
) -> tuple[list[str], dict[str, list[int]], dict[str, list[int]]]:
    """Task order (core first), each task's nested episode order and its validation episodes."""
    core = [str(t) for t in sweep["core_tasks"]]
    unknown = sorted(set(core) - set(context.tasks))
    if unknown:
        raise ValueError(f"core_tasks {unknown} are not tasks of the dataset.")
    rest = sorted(
        (t for t in context.tasks if t not in core),
        key=lambda t: (_score(int(sweep.get("task_order_seed", 0)), "task", t), t),
    )
    order = core + rest
    stratum = _stratum(context)
    pools = {
        task: nested_order(
            [e for e in context.train_pool if context.records[e]["task"] == task],
            stratum,
            context.subset_seed,
        )
        for task in order
    }
    validation = {
        task: [e for e in context.valid_pool if context.records[e]["task"] == task] for task in core
    }
    return order, pools, validation


def _plan_task_diversity(
    context: _Context, key: str, sweep: Mapping[str, Any]
) -> tuple[list[ExperimentPlan], list[str]]:
    order, pools, validation = task_selection(context, sweep)
    core = [str(t) for t in sweep["core_tasks"]]
    counts = [int(e["num_tasks"]) for e in sweep["experiments"]]
    if min(counts) < len(core) or max(counts) > len(order):
        raise ValueError(f"num_tasks must lie in [{len(core)}, {len(order)}].")
    availability = [len(pools[t]) for t in order]
    limits = {k: largest_feasible_budget(availability[:k]) for k in counts}
    budget = sweep.get("episode_budget", "auto")
    if budget == "auto":
        budget = min(limits.values())
    budget = int(budget)
    infeasible = {k: limit for k, limit in limits.items() if budget > limit}
    if infeasible:
        raise ValueError(
            f"Episode budget {budget} is infeasible for task counts {infeasible} "
            "(the largest budget each can supply is shown)."
        )
    notes = [
        f"Sweep {key}: core tasks {core}; task order {order}.",
        f"Sweep {key}: episode budget {budget}; largest feasible per task count {limits}.",
        "Sweep %s: core-task validation episodes %s."
        % (key, {t: len(v) for t, v in validation.items()}),
    ]
    validation_episodes = sorted(e for episodes in validation.values() for e in episodes)
    plans = []
    for experiment in sweep["experiments"]:
        k = int(experiment["num_tasks"])
        quotas = allocate_equally(budget, availability[:k])
        chosen = [e for task, quota in zip(order[:k], quotas) for e in pools[task][:quota]]
        plans.append(
            _finish(
                context,
                experiment=experiment,
                key=key,
                sweep_type=TASK_DIVERSITY,
                parameter={"num_tasks": k, "episode_budget": budget},
                train=chosen,
                validation=validation_episodes,
                deviation=None,
            )
        )
    return plans, notes


def format_matrix(plan: SweepPlan, selected: Sequence[ExperimentPlan]) -> str:
    """The experiment matrix printed by a dry run."""
    lines = [f"Sweep config {plan.name!r}; outputs under {plan.output_root}", *plan.notes, ""]
    header = (
        f"{'id':<10} {'sweep':<5} {'setting':<22} {'episodes':>8} {'anchors':>8} {'val ep':>6} "
        f"{'val anchors':>11} {'batches/ep':>10} {'updates':>8} {'warmup':>6} {'val every':>9} {'success':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for e in selected:
        setting = ", ".join(f"{k}={v}" for k, v in e.parameter.items() if k != "episode_budget")
        lines.append(
            f"{e.id:<10} {e.sweep:<5} {setting:<22} {len(e.train_episodes):>8} {e.train_anchors:>8} "
            f"{len(e.validation_episodes):>6} {e.validation_anchors:>11} {e.batches_per_epoch:>10} "
            f"{e.updates:>8} {e.warmup_steps:>6} {e.validation_every:>9} {e.train_success_rate:>7.3f}"
        )
    lines.append("")
    lines.append(
        f"Total planned optimizer updates: {sum(e.updates for e in selected)} "
        f"across {len(selected)} experiments."
    )
    for e in selected:
        lines.append("")
        lines.append(f"{e.id}: {len(e.tasks)} tasks")
        if e.max_stratum_deviation is not None:
            lines.append(
                f"  largest gap to the proportional (task, outcome) share: {e.max_stratum_deviation:.2f} episodes"
            )
        for task in e.tasks:
            lines.append(
                f"  {task:<28} {e.per_task_train_episodes[task]:>5} episodes "
                f"{e.per_task_train_anchors[task]:>6} anchors"
            )
    return "\n".join(lines)
