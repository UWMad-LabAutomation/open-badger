import numpy as np
import pandas as pd
import pytest

from open_badger.analysis.advantages import labeled_length
from scripts.generate_advantage_labels import (
    GROUPS,
    choose_episode,
    count_table,
    episode_counts,
    label_frame,
    memorization_table,
    separation_table,
    value_sources,
)

TASKS = ["A", "B"]
CONFIG = {
    "advantage": {"n_step": 16, "near_zero": 10.5},
    "chunk_weights": {"before": 0.25, "crossing": 1.0, "after": 1.0, "no_onset": 1.0},
    "critics": {"v": {"kind": "state"}, "q": {"kind": "q"}},
}


def record(task, source, success, length, first=None, split="train"):
    return {"task": task, "source": source, "success": success, "length": length, "first_success_frame": first, "split": split}


def settings():
    records = {
        0: record("A", "rollout", True, 120, first=64),
        1: record("A", "rollout", False, 70),
        2: record("B", "human", True, 50, first=40, split="valid"),
        3: record("B", "rollout", False, 33),
    }
    return {"records": records, "test": {3}, "stride": 16, "horizon": 16, "tasks": TASKS, "onsets": {"A": 32},
            "step_penalty": 1.0, "failure_penalty": 1050.0}


def test_episode_counts_split_and_chunks():
    table = episode_counts(settings(), 16).set_index("episode")
    assert table.loc[0, "labeled_length"] == 65 and table.loc[0, "chunks"] == 5
    assert table.loc[1, "chunks"] == 5 and table.loc[1, "short_chunks"] == 1  # frames 64..69 of 70
    assert table.loc[2, "split"] == "valid" and table.loc[3, "split"] == "test" and table.loc[0, "split"] == "train"
    assert table.loc[0, "terminal_chunks"] == 2  # t=48 (48+16==64) and t=64


def test_count_table_has_unseen_and_totals():
    counts = count_table(episode_counts(settings(), 16))
    pick = lambda **k: counts[(counts[list(k)] == pd.Series(k)).all(axis=1)]  # noqa: E731
    total = pick(group="all", task="ALL", source="rollout", outcome="failure")
    assert total.episodes.iloc[0] == 2 and total.chunks.iloc[0] == 5 + 3
    unseen = counts[(counts.group == "unseen") & (counts.task == "ALL")]
    assert unseen.episodes.sum() == 2 and unseen.chunks.sum() == 3 + 3


def predictions():
    episode, frame, length, task, success, value = [], [], [], [], [], []
    for e, (t, n, ok) in enumerate([(0, 65, True), (0, 70, False)]):
        for f in range(0, n, 16):
            episode.append(e), frame.append(f), length.append(n), task.append(t), success.append(ok)
            value.append(-(n - 1 - f) - 1050.0 * (not ok))
    arrays = {"episode": episode, "frame": frame, "length": length, "task": task, "success": success}
    P = {k: np.array(v) for k, v in arrays.items()}
    P["v__value"] = np.array(value, dtype=np.float32)
    P["q__value_frame"], P["q__value_any"] = P["v__value"] + 5, P["v__value"] - 5
    P["q__value_frame_std"] = P["q__value_any_std"] = np.full(len(frame), 2.0)
    P["q__q"] = P["v__value"] + 1
    return P


def test_label_frame_columns_and_phases():
    sources = {s["name"]: s for s in value_sources(CONFIG)}
    assert set(sources) == {"v", "q_frame", "q_any"}
    df = label_frame(predictions(), sources["v"], "valid", settings(), CONFIG)
    assert np.abs(df.advantage).max() < 1e-4  # a value equal to the return gives no advantage anywhere
    first = df[df.episode == 0].set_index("anchor_frame")
    assert first.loc[0, "chunk_phase"] == "before" and first.loc[0, "divergence_weight"] == 0.25  # chunk 0..15, onset 32
    assert first.loc[16, "chunk_phase"] == "before" and first.loc[32, "chunk_phase"] == "crossing" and first.loc[48, "chunk_phase"] == "after"
    assert first.loc[48, "terminal"] and first.loc[48, "terminal_kind"] == "exact" and first.loc[48, "future_value"] == 0
    assert first.loc[64, "terminal_kind"] == "short" and first.loc[64, "chunk_valid_len"] == 1
    assert not first.loc[0, "terminal"] and first.loc[0, "predicted_future_value"] == pytest.approx(first.loc[16, "value"])
    assert (df[df.episode == 1].chunk_phase.iloc[0] == "before") and (df.source == "rollout").all() and (df.split == "valid").all()


def synthetic(split, noise, start, seed):
    """Twenty rollouts of length 100 whose value is the return plus noise."""
    rng = np.random.default_rng(seed)
    records, columns = {}, {k: [] for k in ("episode", "frame", "length", "task", "success", "v__value")}
    for e in range(start, start + 20):
        ok = e % 2 == 0
        records[e] = record("A", "rollout", ok, 100)
        for f in range(0, 100, 16):
            for key, value in zip(columns, (e, f, 100, 0, ok, -(99 - f) - 1050.0 * (not ok) + rng.normal(0, noise))):
                columns[key].append(value)
    P = {k: np.array(v) for k, v in columns.items()}
    source = {s["name"]: s for s in value_sources(CONFIG)}["v"]
    return label_frame(P, source, split, {**settings(), "records": records}, CONFIG)


def test_memorization_flags_collapsed_training_advantages():
    df = pd.concat([synthetic("train", 0.0, 0, 0), synthetic("valid", 30.0, 100, 1)], ignore_index=True)
    table = memorization_table(df, TASKS, 10.5)
    row = table[(table.task == "ALL") & (table.source == "rollout") & (table.outcome == "all") & (table.chunks == "nonterminal")].iloc[0]
    assert row.n_train == 120 and row.n_unseen == 120
    assert row.adv_std_train < 1e-3 and row.near_zero_train == 1.0
    assert row.adv_std_unseen > 20 and row.adv_std_ratio_train_over_unseen < 0.05
    assert row.value_mae_gap_unseen_minus_train > 10


def test_separation_needs_both_outcomes_and_phases():
    rng = np.random.default_rng(1)
    rows = []
    for e in range(40):
        ok = e % 2 == 0
        for f in range(0, 160, 16):
            rows.append({"value_source": "v", "split": "valid", "task": "A", "source": "rollout", "terminal": False, "episode": e,
                         "outcome": "success" if ok else "failure", "chunk_phase": "after" if f >= 32 else "before",
                         "advantage": rng.normal(5 if ok else -5, 3), "value": rng.normal(-100, 10)})
    table = separation_table(pd.DataFrame(rows), TASKS)
    post = table[(table.group == "unseen") & (table.task == "A") & (table.position == "post")].iloc[0]
    assert post.chunk_auroc_advantage > 0.9 and post.episode_auroc_mean_advantage > 0.95
    assert 0.3 < post.chunk_auroc_value < 0.7
    assert post.mean_advantage_success > 0 > post.mean_advantage_failure


def test_choose_episode_takes_median_held_out_rollout():
    rows = []
    for e, (length, split, source) in {1: (50, "valid", "rollout"), 2: (80, "test", "rollout"), 3: (120, "valid", "rollout"),
                                       4: (90, "train", "rollout"), 5: (10, "valid", "human")}.items():
        rows.append({"task": "A", "source": source, "outcome": "success", "split": split, "episode": e, "labeled_length": length})
    df = pd.DataFrame(rows)
    assert choose_episode(df, "A", "success", None) == 2
    assert choose_episode(df, "A", "success", 4) == 4
    assert choose_episode(df, "A", "failure", None) is None
    assert GROUPS["unseen"] == ("valid", "test") and labeled_length({"success": True, "first_success_frame": 3, "length": 9}) == 4
