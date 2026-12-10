"""Per-episode counts, critic inference over every anchor and the n-step advantage label tables."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from open_badger.analysis.advantages.nstep import (
    CHUNK_PHASES,
    TERMINAL_KINDS,
    ChunkPool,
    anchor_count,
    chunk_phase,
    nstep_advantages,
    phase_weights,
)
from open_badger.data import OUTCOMES_RELATIVE_PATH, load_episode_records
from open_badger.training.sweeps import labeled_length

SPLITS = ("train", "valid", "test")

GROUPS = {"train": ("train",), "valid": ("valid",), "test": ("test",), "unseen": ("valid", "test")}

SOURCES = ("all", "rollout", "human")

OUTCOMES = ("all", "success", "failure")

def job_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Records, test episodes, task order, anchors, onsets and rewards of the configured job."""
    from open_badger.config import load_training_config

    model_config, data_config = load_training_config(config["job"], data_config_path=config.get("data_config"))
    root = Path(data_config["source"]["root"])
    records = load_episode_records(data_config["source"].get("outcomes_path") or root / OUTCOMES_RELATIVE_PATH)
    split_path = (data_config.get("split") or {}).get("path")
    test = {int(e) for e in json.loads(Path(split_path).read_text(encoding="utf-8"))["test_episodes"]} if split_path else set()
    weighting = model_config.get("supervision_weighting") or {}
    value = model_config["value"]
    manifest = config.get("episodes")
    keep = {int(e["episode"]) for e in json.loads(Path(manifest).read_text(encoding="utf-8"))["episodes"]} if manifest else None
    return {
        "records": records, "test": test, "data_config": data_config, "episodes": keep,
        "tasks": list(model_config["input"]["task_names"]),
        "stride": int(data_config["latents"]["anchor_stride"]),
        "horizon": int(data_config["sampling"]["action_horizon"]),
        "onsets": {k: v for k, v in (weighting.get("onsets") or {}).items() if v is not None},
        "step_penalty": float(value.get("step_penalty", 1.0)), "failure_penalty": float(value["failure_penalty"]),
    }

def split_of(record: Mapping[str, Any], episode: int, test: set[int]) -> str:
    """``test``, ``valid`` or ``train`` split of an episode."""
    return "test" if episode in test else "valid" if record.get("split") == "valid" else "train"

def episode_counts(settings: Mapping[str, Any], n_step: int) -> pd.DataFrame:
    """One row per episode with its split, labeled length and number of chunks of each kind."""
    stride, horizon = settings["stride"], settings["horizon"]
    rows = []
    for episode, record in sorted(settings["records"].items()):
        if settings["episodes"] is not None and episode not in settings["episodes"]:
            continue
        length = labeled_length(record)
        anchors = range(0, length, stride)
        rows.append({
            "episode": episode, "task": record["task"], "source": record["source"],
            "split": split_of(record, episode, settings["test"]), "outcome": "success" if record["success"] else "failure",
            "labeled_length": length, "chunks": anchor_count(length, stride),
            "short_chunks": sum(t + horizon > length for t in anchors), "terminal_chunks": sum(t + n_step >= length - 1 for t in anchors),
        })
    return pd.DataFrame(rows)

def count_table(episodes: pd.DataFrame) -> pd.DataFrame:
    """Episodes and chunks by task, split (plus ``unseen`` = valid + test, ``all``), source and outcome."""
    frames = [episodes.assign(group=split) for split in SPLITS]
    frames += [episodes[episodes.split.isin(("valid", "test"))].assign(group="unseen"), episodes.assign(group="all")]
    stacked = pd.concat(frames)
    out = []
    for task_level in (True, False):
        keys = ["group", "task", "source", "outcome"] if task_level else ["group", "source", "outcome"]
        table = stacked.groupby(keys).agg(episodes=("episode", "count"), chunks=("chunks", "sum"), short_chunks=("short_chunks", "sum"),
                                          terminal_chunks=("terminal_chunks", "sum")).reset_index()
        if not task_level:
            table.insert(1, "task", "ALL")
        out.append(table)
    return pd.concat(out, ignore_index=True)

def stage_counts(config: Mapping[str, Any], out: Path) -> None:
    """Write episode and chunk counts per task, split, source and outcome."""
    settings = job_settings(config)
    episodes = episode_counts(settings, int(config["advantage"]["n_step"]))
    table = count_table(episodes)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "counts.csv", index=False)
    episodes.to_csv(out / "episodes.csv", index=False)
    pivot = (table[(table.task != "ALL")].groupby(["task", "group"])[["episodes", "chunks"]].sum().unstack("group").fillna(0).astype(int))
    pivot = pivot.reindex(columns=[(m, g) for m in ("episodes", "chunks") for g in (*SPLITS, "unseen") if (m, g) in pivot.columns])
    print(pivot.to_string())
    total = table[(table.task == "ALL") & (table.source == "rollout")].groupby("group")[["episodes", "chunks"]].sum()
    print("\nautonomous rollouts (all tasks):\n" + total.to_string())

def _anchor_rows(dataset: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(actions, is_pad, task, episode, frame)`` of every anchor of a (sub)set, without reading any latents."""
    import torch
    from torch.utils.data import Subset

    base, indices = (dataset.dataset, list(dataset.indices)) if isinstance(dataset, Subset) else (dataset, list(range(len(dataset))))
    frames = base.anchor_table()[1]
    actions, pads, tasks, episodes, anchor = [], [], [], [], []
    for i in indices:
        action, pad, task, episode = base.action_chunk(i)
        actions.append(action), pads.append(pad), tasks.append(task), episodes.append(episode), anchor.append(int(frames[i]))
    return (torch.stack(actions).numpy(), torch.stack(pads).numpy(), np.array(tasks), np.array(episodes), np.array(anchor))

def _restrict(dataset: Any, keep: set[int]) -> Any:
    """The anchors of a (sub)set that belong to the given episodes."""
    from torch.utils.data import Subset

    base, indices = (dataset.dataset, list(dataset.indices)) if isinstance(dataset, Subset) else (dataset, list(range(len(dataset))))
    episodes = base.anchor_episodes()
    return Subset(base, [i for i in indices if episodes[i] in keep])

def stage_infer(config: Mapping[str, Any], out: Path, batch_size: int | None, workers: int | None) -> None:
    """Run both critics over every anchor and save the values of each split."""
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    from open_badger.data import classes_to_returns, episode_sources
    from open_badger.evaluation.loading import load_critic, loader_options
    from open_badger.training.datasets import prepare_training_data
    from open_badger.training.run import build_parser

    argv = ["--config", str(config["job"]), "--all-sources"]
    if config.get("data_config"):
        argv += ["--data-config", str(config["data_config"])]
    args = build_parser().parse_args(argv)
    _, data_config, train_set, metadata, valid = prepare_training_data(args, held_out="valid")
    _, _, _, _, test = prepare_training_data(args, held_out="test")
    datasets = {"train": [train_set], "valid": list(valid.values()), "test": list(test.values())}
    settings = job_settings(config)
    if settings["episodes"] is not None:
        datasets = {split: [d for d in (_restrict(d, settings["episodes"]) for d in subsets) if len(d)] for split, subsets in datasets.items()}
        expected = episode_counts(settings, int(config["advantage"]["n_step"])).groupby("split").chunks.sum().to_dict()
        found = {split: sum(len(d) for d in subsets) for split, subsets in datasets.items()}
        if any(found[split] != expected.get(split, 0) for split in SPLITS):
            raise ValueError(f"Anchors of the selected episodes {found} do not match the outcomes records {expected}.")
    records = load_episode_records(data_config["source"].get("outcomes_path") or Path(data_config["source"]["root"]) / OUTCOMES_RELATIVE_PATH)
    loader = loader_options(data_config, batch_size, workers)

    models: dict[str, tuple[str, Any]] = {}
    info: dict[str, Any] = {}
    for name, spec in config["critics"].items():
        model, step = load_critic(Path(spec["config"]), None, Path(spec["checkpoint"]), metadata, train_set.meta)
        if bool(model.use_actions) != (spec["kind"] == "q"):
            raise ValueError(f"Critic {name!r} is declared {spec['kind']!r} but use_actions={model.use_actions}.")
        models[name] = (spec["kind"], model)
        info[name] = {**spec, "step": step}
    tasks = [list(m.task_names) for _, m in models.values()]
    if any(t != tasks[0] for t in tasks):
        raise ValueError("The critics disagree on the task order.")
    ref = next(iter(models.values()))[1]
    return_config = train_set.config
    grid = classes_to_returns(torch.arange(ref.num_value_bins), return_config)

    marginal = config["marginalization"]
    pool_state = None
    if any(kind == "q" for kind, _ in models.values()):
        parts = [_anchor_rows(d) for subsets in datasets.values() for d in subsets]
        actions, pads, ptasks, pepisodes, pframes = (np.concatenate([p[i] for p in parts]) for i in range(5))
        sources = episode_sources(records, np.unique(pepisodes).tolist())
        keep = np.array([sources[int(e)] in marginal["pool_sources"] for e in pepisodes])
        if not keep.any():
            raise ValueError(f"No anchors come from the pool sources {marginal['pool_sources']}.")
        pool_state = (ChunkPool(ptasks[keep], pepisodes[keep], pframes[keep], seed=int(marginal["seed"])), torch.from_numpy(actions[keep]),
                      torch.from_numpy(pads[keep]))
        print(f"action pool: {int(keep.sum())} chunks from sources {marginal['pool_sources']}")

    def expected(model: Any, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return (outputs["probabilities"].float() * grid.to(outputs["probabilities"].device)).sum(-1)

    @torch.no_grad()
    def score(split: str) -> dict[str, np.ndarray]:
        rows: dict[str, list[np.ndarray]] = defaultdict(list)

        def add(name: str, values: Any) -> None:
            rows[name].append(torch.as_tensor(values).detach().float().cpu().numpy())

        batches = DataLoader(ConcatDataset(datasets[split]), batch_size=int(loader.get("batch_size", 1)), shuffle=False,
                             num_workers=int(loader.get("num_workers", 0)), pin_memory=bool(loader.get("pin_memory", False)) and torch.cuda.is_available())
        for batch in batches:
            for name, key in (("episode", "episode_index"), ("frame", "frame_index"), ("task", "task_id"), ("length", "episode_length"),
                              ("success", "success"), ("return", "return")):
                add(name, torch.as_tensor(batch[key]))
            task_ids, episode_ids, frame_ids = (torch.as_tensor(batch[k]).reshape(-1).tolist() for k in ("task_id", "episode_index", "frame_index"))
            for name, (kind, model) in models.items():
                inputs = model.preprocess_batch(batch)
                if kind == "state":
                    add(f"{name}__value", expected(model, model(inputs)))
                    continue
                add(f"{name}__q", expected(model, model(inputs)))
                pool, pool_actions, pool_pads = pool_state
                for tag in ("any", "frame"):
                    draws = []
                    for _ in range(int(marginal["samples"])):
                        picks = pool.any_frame(task_ids, episode_ids) if tag == "any" else pool.frame_matched(task_ids, frame_ids, episode_ids)
                        picks = torch.from_numpy(picks)
                        action = pool_actions[picks].to(model.device, torch.float32)
                        swapped = {**inputs, "action": model._normalize(action, model.action_q01, model.action_q99),
                                   "action_is_pad": pool_pads[picks].to(model.device, torch.bool)}
                        draws.append(expected(model, model(swapped)))
                    draws = torch.stack(draws)
                    add(f"{name}__value_{tag}", draws.mean(0))
                    add(f"{name}__value_{tag}_std", draws.std(0))
        merged = {name: np.concatenate(parts) for name, parts in rows.items()}
        for name in ("episode", "frame", "task", "length"):
            merged[name] = merged[name].astype(np.int64)
        merged["success"] = merged["success"].astype(bool)
        return merged

    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        if not datasets[split]:
            counts[split] = 0
            continue
        predictions = score(split)
        np.savez_compressed(out / f"predictions_{split}.npz", **predictions)
        counts[split] = int(len(predictions["frame"]))
        print(f"{split}: {counts[split]} anchors")
    meta = {"tasks": tasks[0], "anchor_stride": int(data_config["latents"]["anchor_stride"]), "horizon": int(data_config["sampling"]["action_horizon"]),
            "step_penalty": return_config.step_penalty, "failure_penalty": return_config.failure_penalty, "num_bins": return_config.num_bins,
            "critics": info, "marginalization": dict(marginal), "anchors": counts}
    (out / "inference.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def value_sources(config: Mapping[str, Any]) -> list[dict[str, str | None]]:
    """``name``, ``critic`` and the prediction columns of every value source."""
    out: list[dict[str, str | None]] = []
    for critic, spec in config["critics"].items():
        if spec["kind"] == "state":
            out.append({"name": critic, "critic": critic, "value": f"{critic}__value", "q": None, "spread": None})
        else:
            for tag in ("frame", "any"):
                out.append({"name": f"{critic}_{tag}", "critic": critic, "value": f"{critic}__value_{tag}", "q": f"{critic}__q",
                            "spread": f"{critic}__value_{tag}_std"})
    return out

def label_frame(P: Mapping[str, np.ndarray], source: Mapping[str, str | None], split: str, settings: Mapping[str, Any], config: Mapping[str, Any]) -> pd.DataFrame:
    """Advantage labels of one split and value source, with chunk phases and loss weights."""
    n, stride, horizon = int(config["advantage"]["n_step"]), settings["stride"], settings["horizon"]
    tasks, records = settings["tasks"], settings["records"]
    result = nstep_advantages(
        episode=P["episode"], frame=P["frame"], length=P["length"], success=P["success"], value=P[source["value"]], n=n, anchor_stride=stride,
        step_penalty=settings["step_penalty"], failure_penalty=settings["failure_penalty"],
    )
    onset = np.array([settings["onsets"].get(tasks[t], np.nan) for t in P["task"]], dtype=np.float64)
    phase = chunk_phase(P["frame"], P["length"], horizon, onset)
    frame = P["frame"]
    df = pd.DataFrame({
        "value_source": source["name"], "critic": source["critic"], "episode": P["episode"], "task": [tasks[t] for t in P["task"]],
        "source": [records[int(e)]["source"] for e in P["episode"]], "split": split, "critic_seen": split == "train",
        "outcome": np.where(P["success"], "success", "failure"), "anchor_frame": frame, "action_horizon": horizon,
        "chunk_valid_len": np.minimum(horizon, P["length"] - frame), "labeled_length": P["length"],
        "terminal": result["terminal_kind"] > 0, "terminal_kind": [TERMINAL_KINDS[k] for k in result["terminal_kind"]],
        "reward_steps": result["reward_steps"], "reward_sum": result["reward_sum"], "mc_return": result["monte_carlo_return"],
        "value": P[source["value"]].astype(np.float64), "future_value": result["future_value"],
        "predicted_future_value": result["predicted_future_value"], "advantage": result["advantage"],
        "n_step": n, "onset": onset, "chunk_phase": [CHUNK_PHASES[k] for k in phase],
        "divergence_weight": phase_weights(phase, config.get("chunk_weights")),
        "q_recorded": P[source["q"]].astype(np.float64) if source["q"] else np.nan,
        "value_action_std": P[source["spread"]].astype(np.float64) if source["spread"] else np.nan,
    })
    return df

def stage_labels(config: Mapping[str, Any], out: Path) -> None:
    """Write ``advantage_labels.parquet`` for every split and value source, checking the chunk counts."""
    settings = job_settings(config)
    expected = episode_counts(settings, int(config["advantage"]["n_step"])).groupby("split").chunks.sum().to_dict()
    frames = []
    for split in SPLITS:
        if not expected.get(split, 0):
            continue
        P = dict(np.load(out / f"predictions_{split}.npz"))
        if len(P["frame"]) != expected.get(split, 0):
            raise ValueError(f"{split}: {len(P['frame'])} scored anchors but the outcomes records give {expected.get(split, 0)} chunks.")
        frames += [label_frame(P, source, split, settings, config) for source in value_sources(config)]
    labels = pd.concat(frames, ignore_index=True)
    labels.to_parquet(out / "advantage_labels.parquet", index=False)
    print(f"{len(labels)} label rows ({labels.groupby('value_source').size().to_dict()}) -> {out / 'advantage_labels.parquet'}")
