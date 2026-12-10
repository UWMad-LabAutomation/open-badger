"""Offline n-step advantage labels of every action chunk, from a state-value critic and a marginalized action-conditioned one.

Stages (each reads what the earlier ones wrote under ``output_dir``; none trains anything):

* ``counts``  (no critic) episodes and chunks per task, split, source and outcome.
* ``infer``   (GPU) values of every anchor: V(s) of the action-free critic; for the action-conditioned critic Q(s, a) with
  the recorded chunk and V(s) as the mean of Q over recorded chunks of other episodes of the same task, drawn from any frame
  (``_any``) and from the nearest anchor frame (``_frame``).
* ``labels``  ``A(t) = R + V(t+n) - V(t)`` for each value source, with terminal rewards and zero terminal values, the divergence
  phase and loss weight of the chunk, and the train / valid / test split (``advantage_labels.parquet``).
* ``analyze`` distributions of train versus held-out advantages (memorization), value quality, outcome separation after the
  divergence onset, temporal profiles, noise and agreement between critics.
* ``curves``  value and advantage curves with camera frames of a held-out success and failure of the configured tasks.

    python scripts/generate_advantage_labels.py --config configs/analysis/advantage_labels.yaml --stages counts
    python scripts/generate_advantage_labels.py --config configs/analysis/advantage_labels.yaml --stages infer labels analyze curves
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from open_badger.analysis.advantages import (
    CHUNK_PHASES,
    TERMINAL_KINDS,
    ChunkPool,
    anchor_count,
    chunk_phase,
    labeled_length,
    nstep_advantages,
    phase_weights,
)
from open_badger.data import OUTCOMES_RELATIVE_PATH, load_episode_records
from open_badger.training.critic_evaluation import advantage_summary, auroc

STAGES = ("counts", "infer", "labels", "analyze", "curves")
SPLITS = ("train", "valid", "test")
GROUPS = {"train": ("train",), "valid": ("valid",), "test": ("test",), "unseen": ("valid", "test")}
SOURCES = ("all", "rollout", "human")
OUTCOMES = ("all", "success", "failure")


def read_config(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def job_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Records, test episodes, task order, anchors, onsets and rewards of the configured job."""
    from open_badger.config import load_training_config

    model_config, data_config = load_training_config(config["job"])
    root = Path(data_config["source"]["root"])
    records = load_episode_records(data_config["source"].get("outcomes_path") or root / OUTCOMES_RELATIVE_PATH)
    split_path = (data_config.get("split") or {}).get("path")
    test = {int(e) for e in json.loads(Path(split_path).read_text(encoding="utf-8"))["test_episodes"]} if split_path else set()
    weighting = model_config.get("supervision_weighting") or {}
    value = model_config["value"]
    return {
        "records": records, "test": test, "data_config": data_config,
        "tasks": list(model_config["input"]["task_names"]),
        "stride": int(data_config["latents"]["anchor_stride"]),
        "horizon": int(data_config["sampling"]["action_horizon"]),
        "onsets": {k: v for k, v in (weighting.get("onsets") or {}).items() if v is not None},
        "step_penalty": float(value.get("step_penalty", 1.0)), "failure_penalty": float(value["failure_penalty"]),
    }


def split_of(record: Mapping[str, Any], episode: int, test: set[int]) -> str:
    return "test" if episode in test else "valid" if record.get("split") == "valid" else "train"


def episode_counts(settings: Mapping[str, Any], n_step: int) -> pd.DataFrame:
    """One row per episode with its split, labeled length and number of chunks of each kind."""
    stride, horizon = settings["stride"], settings["horizon"]
    rows = []
    for episode, record in sorted(settings["records"].items()):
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


# ---- inference --------------------------------------------------------------------------------------------------------------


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


def stage_infer(config: Mapping[str, Any], out: Path, batch_size: int | None, workers: int | None) -> None:
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    from open_badger.data import classes_to_returns, episode_sources
    from open_badger.training.datasets import prepare_training_data
    from open_badger.training.run import build_parser
    from scripts.evaluate_factorized_critic import load_critic
    from scripts.evaluate_value_critic import loader_options

    args = build_parser().parse_args(["--config", str(config["job"]), "--all-sources"])
    _, data_config, train_set, metadata, valid = prepare_training_data(args, held_out="valid")
    _, _, _, _, test = prepare_training_data(args, held_out="test")
    datasets = {"train": [train_set], "valid": list(valid.values()), "test": list(test.values())}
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
        predictions = score(split)
        np.savez_compressed(out / f"predictions_{split}.npz", **predictions)
        counts[split] = int(len(predictions["frame"]))
        print(f"{split}: {counts[split]} anchors")
    meta = {"tasks": tasks[0], "anchor_stride": int(data_config["latents"]["anchor_stride"]), "horizon": int(data_config["sampling"]["action_horizon"]),
            "step_penalty": return_config.step_penalty, "failure_penalty": return_config.failure_penalty, "num_bins": return_config.num_bins,
            "critics": info, "marginalization": dict(marginal), "anchors": counts}
    (out / "inference.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---- labels -----------------------------------------------------------------------------------------------------------------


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
    settings = job_settings(config)
    expected = episode_counts(settings, int(config["advantage"]["n_step"])).groupby("split").chunks.sum().to_dict()
    frames = []
    for split in SPLITS:
        P = dict(np.load(out / f"predictions_{split}.npz"))
        if len(P["frame"]) != expected.get(split, 0):
            raise ValueError(f"{split}: {len(P['frame'])} scored anchors but the outcomes records give {expected.get(split, 0)} chunks.")
        frames += [label_frame(P, source, split, settings, config) for source in value_sources(config)]
    labels = pd.concat(frames, ignore_index=True)
    labels.to_parquet(out / "advantage_labels.parquet", index=False)
    print(f"{len(labels)} label rows ({labels.groupby('value_source').size().to_dict()}) -> {out / 'advantage_labels.parquet'}")


# ---- analysis ---------------------------------------------------------------------------------------------------------------


def select(df: pd.DataFrame, *, group: str | None = None, task: str = "ALL", source: str = "all", outcome: str = "all", nonterminal: bool = False) -> pd.DataFrame:
    mask = np.ones(len(df), bool)
    if group is not None:
        mask &= df.split.isin(GROUPS[group]).to_numpy()
    if task != "ALL":
        mask &= (df.task == task).to_numpy()
    if source != "all":
        mask &= (df.source == source).to_numpy()
    if outcome != "all":
        mask &= (df.outcome == outcome).to_numpy()
    if nonterminal:
        mask &= ~df.terminal.to_numpy()
    return df[mask]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def distribution_table(df: pd.DataFrame, tasks: list[str], near: float) -> pd.DataFrame:
    rows = []
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            g = select(d, group=group)
            for task in ("ALL", *tasks):
                gt = select(g, task=task)
                for source in SOURCES:
                    for outcome in OUTCOMES:
                        for nonterminal in (False, True):
                            s = select(gt, source=source, outcome=outcome, nonterminal=nonterminal)
                            if len(s):
                                a = s.advantage.to_numpy()
                                rows.append({"value_source": vs, "group": group, "task": task, "source": source, "outcome": outcome,
                                             "chunks": "nonterminal" if nonterminal else "all", "episodes": s.episode.nunique(),
                                             **advantage_summary(a, near), "mean_abs": float(np.abs(a).mean())})
    return pd.DataFrame(rows)


def memorization_table(df: pd.DataFrame, tasks: list[str], near: float) -> pd.DataFrame:
    """Training versus held-out advantage spread and value error: collapse toward zero on training episodes shows memorization."""
    rows = []
    for vs, d in df.groupby("value_source"):
        for task in ("ALL", *tasks):
            for source in SOURCES:
                for outcome in OUTCOMES:
                    for nonterminal in (True, False):
                        sides = {g: select(d, group=g, task=task, source=source, outcome=outcome, nonterminal=nonterminal) for g in ("train", "unseen")}
                        if min(len(s) for s in sides.values()) < 10:
                            continue
                        row = {"value_source": vs, "task": task, "source": source, "outcome": outcome, "chunks": "nonterminal" if nonterminal else "all"}
                        for g, s in sides.items():
                            a, v, r = s.advantage.to_numpy(), s.value.to_numpy(), s.mc_return.to_numpy()
                            row.update({f"n_{g}": len(s), f"adv_std_{g}": float(a.std()), f"adv_mean_abs_{g}": float(np.abs(a).mean()),
                                        f"near_zero_{g}": float((np.abs(a) <= near).mean()), f"value_mae_{g}": float(np.abs(v - r).mean()),
                                        f"value_corr_{g}": _corr(v, r)})
                        row.update({
                            "adv_std_ratio_train_over_unseen": row["adv_std_train"] / row["adv_std_unseen"] if row["adv_std_unseen"] else float("nan"),
                            "near_zero_gap_train_minus_unseen": row["near_zero_train"] - row["near_zero_unseen"],
                            "value_mae_gap_unseen_minus_train": row["value_mae_unseen"] - row["value_mae_train"],
                        })
                        rows.append(row)
    return pd.DataFrame(rows)


def value_quality_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Error of the value estimate against the return, and for Q-based sources the action sensitivity that validates marginalizing."""
    rows = []
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            for task in ("ALL", *tasks):
                s = select(d, group=group, task=task, source="rollout")
                if not len(s):
                    continue
                v, r = s.value.to_numpy(), s.mc_return.to_numpy()
                row = {"value_source": vs, "group": group, "task": task, "chunks": len(s), "value_mae": float(np.abs(v - r).mean()),
                       "value_bias": float((v - r).mean()), "value_corr": _corr(v, r)}
                if s.q_recorded.notna().any():
                    q = s.q_recorded.to_numpy()
                    row.update({"q_recorded_mae": float(np.abs(q - r).mean()), "q_recorded_corr": _corr(q, r),
                                "mean_abs_q_minus_value": float(np.abs(q - v).mean()), "value_action_std": float(s.value_action_std.mean())})
                rows.append(row)
    return pd.DataFrame(rows)


def separation_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Do advantages of autonomous successes exceed those of failures, by position relative to the divergence onset?"""
    rows = []
    positions = {"all": None, "before": ("before",), "post": ("crossing", "after")}
    for vs, d in df.groupby("value_source"):
        for group in GROUPS:
            for task in ("ALL", *tasks):
                s = select(d, group=group, task=task, source="rollout", nonterminal=True)
                for position, phases in positions.items():
                    p = s if phases is None else s[s.chunk_phase.isin(phases)]
                    ok = p.outcome.to_numpy() == "success"
                    if ok.sum() < 5 or (~ok).sum() < 5:
                        continue
                    per_episode = p.groupby("episode").agg(advantage=("advantage", "mean"), outcome=("outcome", "first"))
                    episode_ok = (per_episode.outcome == "success").to_numpy()
                    a = p.advantage.to_numpy()
                    rows.append({
                        "value_source": vs, "group": group, "task": task, "position": position, "chunks": len(p),
                        "episodes_success": int(episode_ok.sum()), "episodes_failure": int((~episode_ok).sum()),
                        "mean_advantage_success": float(a[ok].mean()), "mean_advantage_failure": float(a[~ok].mean()),
                        "positive_fraction_success": float((a[ok] > 0).mean()), "positive_fraction_failure": float((a[~ok] > 0).mean()),
                        "chunk_auroc_advantage": auroc(a, ok), "chunk_auroc_value": auroc(p.value.to_numpy(), ok),
                        "episode_auroc_mean_advantage": auroc(per_episode.advantage.to_numpy(), episode_ok),
                    })
    return pd.DataFrame(rows)


def profile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean value, return and advantage of autonomous rollouts by task, outcome and anchor frame (and frame relative to the onset)."""
    rows = []
    for vs, d in df[df.source == "rollout"].groupby("value_source"):
        for group in ("train", "unseen"):
            g = select(d, group=group)
            table = (g.groupby(["task", "outcome", "anchor_frame"]).agg(
                chunks=("advantage", "size"), onset=("onset", "first"), mean_value=("value", "mean"), mean_return=("mc_return", "mean"),
                mean_advantage=("advantage", "mean"), positive_fraction=("advantage", lambda a: float((a > 0).mean())),
                mean_weight=("divergence_weight", "mean")).reset_index())
            table.insert(0, "group", group)
            table.insert(0, "value_source", vs)
            table["frame_from_onset"] = table.anchor_frame - table.onset
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def noise_table(df: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Sign flips and lag-1 correlation of the advantage between consecutive nonterminal chunks of an episode."""
    rows = []
    for vs, d in df.groupby("value_source"):
        d = d[~d.terminal]
        nxt = d[["episode", "anchor_frame", "advantage"]].assign(anchor_frame=lambda x: x.anchor_frame - stride)
        paired = d.merge(nxt, on=["episode", "anchor_frame"], suffixes=("", "_next"))
        for group in GROUPS:
            for source in SOURCES:
                p = select(paired, group=group, source=source)
                if len(p) > 10:
                    a, b = p.advantage.to_numpy(), p.advantage_next.to_numpy()
                    rows.append({"value_source": vs, "group": group, "source": source, "pairs": len(p), "sign_flip_rate": float((np.sign(a) != np.sign(b)).mean()),
                                 "lag1_corr": _corr(a, b)})
    return pd.DataFrame(rows)


def agreement_table(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Agreement of the advantages (and values) of every pair of value sources on the same chunks."""
    names = sorted(df.value_source.unique())
    rows = []
    index = ["episode", "anchor_frame", "task", "source", "split"]
    nonterminal = df[~df.terminal]
    wide = nonterminal.pivot_table(index=index, columns="value_source", values="advantage").reset_index().merge(
        nonterminal.pivot_table(index=index, columns="value_source", values="value").reset_index(), on=index, suffixes=("", "__value"))
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for group in GROUPS:
                for task in ("ALL", *tasks):
                    s = wide[wide.split.isin(GROUPS[group]) & ((wide.task == task) if task != "ALL" else True)].dropna(subset=[first, second])
                    if len(s) < 20:
                        continue
                    a, b = s[first].to_numpy(), s[second].to_numpy()
                    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
                    rows.append({"first": first, "second": second, "group": group, "task": task, "chunks": len(s), "advantage_pearson": _corr(a, b),
                                 "advantage_spearman": _corr(ra, rb), "sign_agreement": float((np.sign(a) == np.sign(b)).mean()),
                                 "mean_abs_difference": float(np.abs(a - b).mean()),
                                 "value_pearson": _corr(s[f"{first}__value"].to_numpy(), s[f"{second}__value"].to_numpy())})
    return pd.DataFrame(rows)


def stage_analyze(config: Mapping[str, Any], out: Path) -> None:
    settings = job_settings(config)
    df = pd.read_parquet(out / "advantage_labels.parquet")
    tasks, near = settings["tasks"], float(config["advantage"]["near_zero"])
    directory = out / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "advantage_distribution": distribution_table(df, tasks, near), "memorization": memorization_table(df, tasks, near),
        "value_quality": value_quality_table(df, tasks), "outcome_separation": separation_table(df, tasks), "temporal_profile": profile_table(df),
        "noise": noise_table(df, settings["stride"]), "agreement": agreement_table(df, tasks),
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    show = lambda t, **kw: t.to_string(index=False, float_format=lambda x: f"{x:.3f}", **kw)  # noqa: E731
    mem = tables["memorization"]
    print("memorization, autonomous, nonterminal chunks, all tasks:")
    print(show(mem[(mem.task == "ALL") & (mem.source == "rollout") & (mem.outcome == "all") & (mem.chunks == "nonterminal")][
        ["value_source", "n_train", "n_unseen", "adv_std_train", "adv_std_unseen", "adv_std_ratio_train_over_unseen", "near_zero_train", "near_zero_unseen",
         "value_mae_train", "value_mae_unseen"]]))
    sep = tables["outcome_separation"]
    print("\nautonomous success vs failure after the onset, held-out, all tasks:")
    print(show(sep[(sep.group == "unseen") & (sep.task == "ALL") & (sep.position == "post")][
        ["value_source", "chunks", "mean_advantage_success", "mean_advantage_failure", "chunk_auroc_advantage", "chunk_auroc_value", "episode_auroc_mean_advantage"]]))
    print(f"\ntables written to {directory}")


# ---- curves -----------------------------------------------------------------------------------------------------------------


def choose_episode(df: pd.DataFrame, task: str, outcome: str, override: int | None) -> int | None:
    """The configured episode, else the median-length held-out autonomous rollout of the outcome."""
    if override is not None:
        return int(override)
    s = df[(df.task == task) & (df.source == "rollout") & (df.outcome == outcome) & df.split.isin(GROUPS["unseen"])]
    lengths = s.groupby("episode").labeled_length.first().sort_values(kind="mergesort")
    return int(lengths.index[(len(lengths) - 1) // 2]) if len(lengths) else None


def choose_frames(episode_rows: pd.DataFrame, count: int) -> list[int]:
    """Evenly spaced anchors plus the onset chunk and the most extreme advantages of the first value source."""
    first = episode_rows[episode_rows.value_source == episode_rows.value_source.iloc[0]].sort_values("anchor_frame")
    frames = first.anchor_frame.to_numpy()
    picks = {int(frames[i]) for i in np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)}
    crossing = first[first.chunk_phase == "crossing"].anchor_frame
    picks |= {int(f) for f in crossing.iloc[:1]}
    picks |= {int(first.anchor_frame.iloc[first.advantage.argmin()]), int(first.anchor_frame.iloc[first.advantage.argmax()])}
    return sorted(picks)


def plot_trajectory(rows: pd.DataFrame, provider: Any, frames: list[int], title: str, path: Path, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(rows.value_source))
    colors = plt.get_cmap("tab10")
    first = rows[rows.value_source == names[0]].sort_values("anchor_frame")
    onset = first.onset.iloc[0]
    cameras = len(provider(int(first.episode.iloc[0]), int(first.anchor_frame.iloc[0])))
    k = len(frames)
    fig = plt.figure(figsize=(max(2.3 * k, 10), 7.5 + 1.5 * cameras), constrained_layout=True)
    grid = fig.add_gridspec(2 + cameras, k, height_ratios=[3, 3, *[1.4] * cameras])
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])]
    top, bottom = axes
    top.plot(first.anchor_frame, first.mc_return, color="black", ls="--", lw=1.4, label="return G(t)")
    width = 16 / (len(names) + 1)
    for i, name in enumerate(names):
        r = rows[rows.value_source == name].sort_values("anchor_frame")
        top.plot(r.anchor_frame, r.value, marker="o", ms=3, color=colors(i), label=f"V(t) {name}")
        bottom.bar(r.anchor_frame + (i - (len(names) - 1) / 2) * width, r.advantage, width=width, color=colors(i), label=f"A(t) {name}",
                   edgecolor=["black" if t else colors(i) for t in r.terminal], linewidth=0.8)
    letters = "ABCDEFGHIJKLMNOP"
    for ax in axes:
        if not np.isnan(onset):
            ax.axvspan(onset - 16, onset + 16, color="tab:red", alpha=0.10)
            ax.axvline(onset, color="tab:red", lw=1.2, label="divergence onset (+-16)" if ax is top else None)
        ax.grid(alpha=0.25)
        for j, f in enumerate(frames):
            ax.axvline(f, color="grey", lw=0.5, alpha=0.5)
    for j, f in enumerate(frames):
        top.annotate(letters[j], (f, top.get_ylim()[1]), ha="center", va="top", fontsize=9, fontweight="bold")
    bottom.axhline(0, color="black", lw=0.8)
    top.set_ylabel("return / value")
    bottom.set_ylabel("n-step advantage")
    bottom.set_xlabel("anchor frame (bold edge: terminal chunk)")
    top.legend(fontsize=7, ncol=3, loc="lower right")
    bottom.legend(fontsize=7, ncol=3, loc="lower right")
    top.set_title(title, fontsize=10)
    episode = int(first.episode.iloc[0])
    for j, f in enumerate(frames):
        images = provider(episode, f)
        advantages = "  ".join(f"{rows[(rows.value_source == n) & (rows.anchor_frame == f)].advantage.iloc[0]:+.0f}" for n in names)
        for c in range(cameras):
            ax = fig.add_subplot(grid[2 + c, j])
            ax.imshow(images[c])
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_title(f"{letters[j]}: t={f}\nA {advantages}", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def stage_curves(config: Mapping[str, Any], out: Path) -> None:
    from open_badger.analysis.comparisons import DatasetFrames

    settings = job_settings(config)
    df = pd.read_parquet(out / "advantage_labels.parquet")
    curves = config["curves"]
    provider = DatasetFrames(settings["data_config"])
    directory = out / "curves"
    for task in curves["tasks"]:
        for outcome in ("success", "failure"):
            override = ((curves.get("episodes") or {}).get(task) or {}).get(outcome)
            episode = choose_episode(df, task, outcome, override)
            if episode is None:
                print(f"{task} {outcome}: no held-out autonomous episode")
                continue
            rows = df[df.episode == episode]
            split = rows.split.iloc[0]
            frames = choose_frames(rows, int(curves["images"]))
            onset = rows.onset.iloc[0]
            title = f"{task} {outcome}, episode {episode} ({split}, {'seen' if split == 'train' else 'held out'} by the critics), onset {onset:g}"
            stem = f"{task}_{outcome}_ep{episode}"
            plot_trajectory(rows, provider, frames, title, directory / f"{stem}.png", int(curves["dpi"]))
            rows.sort_values(["value_source", "anchor_frame"]).to_csv(directory / f"{stem}.csv", index=False)
            print(f"{stem}: {len(frames)} frames -> {directory / (stem + '.png')}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/analysis/advantage_labels.yaml"))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = read_config(args.config)
    out = args.output_dir or Path(config["output_dir"])
    for stage in STAGES:
        if stage not in args.stages:
            continue
        print(f"== {stage}")
        if stage == "counts":
            stage_counts(config, out)
        elif stage == "infer":
            stage_infer(config, out, args.batch_size, args.num_workers)
        elif stage == "labels":
            stage_labels(config, out)
        elif stage == "analyze":
            stage_analyze(config, out)
        else:
            stage_curves(config, out)


if __name__ == "__main__":
    main()
