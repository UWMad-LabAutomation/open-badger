""""""

import numpy as np
import pandas as pd
import pytest

from open_badger.analysis.advantages.curves import choose_episode
from open_badger.analysis.advantages.labels import (
    GROUPS,
    count_table,
    episode_counts,
    label_frame,
    value_sources,
)
from open_badger.analysis.advantages.nstep import (
    AFTER,
    BEFORE,
    CROSSING,
    NO_ONSET,
    TERMINAL_EXACT,
    TERMINAL_SHORT,
    anchor_count,
    chunk_phase,
    nstep_advantages,
    phase_weights,
)
from open_badger.analysis.advantages.report import memorization_table, separation_table
from open_badger.training.sweeps import labeled_length

STRIDE, STEP, PENALTY = 16, 1.0, 1050.0


def episode_table(lengths, successes, seed=0):
    rng = np.random.default_rng(seed)
    episode, frame, length, success, value = [], [], [], [], []
    for e, (n, ok) in enumerate(zip(lengths, successes)):
        for t in range(0, n, STRIDE):
            episode.append(e), frame.append(t), length.append(n), success.append(ok)
            value.append(-(n - 1 - t) - PENALTY * (not ok) + rng.normal(0, 20))
    return {k: np.array(v) for k, v in dict(episode=episode, frame=frame, length=length, success=success, value=value).items()}


def run(table, n=16):
    return nstep_advantages(**table, n=n, anchor_stride=STRIDE, step_penalty=STEP, failure_penalty=PENALTY)


def test_nonterminal_chunk_is_minus_n_plus_value_difference():
    table = episode_table([100], [True])
    out = run(table)
    v = table["value"]
    assert out["advantage"][0] == pytest.approx(-16 + v[1] - v[0])
    assert out["terminal_kind"][0] == 0 and out["future_value"][0] == v[1] and out["reward_sum"][0] == -16


def test_exact_terminal_success_uses_zero_value_and_no_penalty():
    table = episode_table([65], [True])  # anchors 0, 16, 32, 48, 64; last frame 64
    out = run(table)
    last = len(table["frame"]) - 1
    assert table["frame"][last] == 64
    assert out["terminal_kind"][3] == TERMINAL_EXACT  # t=48, 48 + 16 == 64
    assert out["advantage"][3] == pytest.approx(-16 - table["value"][3])
    assert out["future_value"][3] == 0 and out["predicted_future_value"][3] == table["value"][4]
    assert out["advantage"][last] == pytest.approx(-table["value"][last])  # at the last frame itself: no reward left


def test_exact_terminal_failure_adds_penalty():
    table = episode_table([65], [False])
    out = run(table)
    assert out["reward_sum"][3] == -16 - PENALTY
    assert out["advantage"][3] == pytest.approx(-16 - PENALTY - table["value"][3])


def test_short_terminal_chunk_is_full_return_minus_value():
    table = episode_table([60], [False])  # anchors 0..48; last frame 59; t=48 has 11 steps left
    out = run(table)
    assert out["terminal_kind"][3] == TERMINAL_SHORT
    assert out["reward_steps"][3] == 11
    assert out["reward_sum"][3] == -11 - PENALTY
    assert out["advantage"][3] == pytest.approx(out["monte_carlo_return"][3] - table["value"][3])
    assert np.isnan(out["predicted_future_value"][3])


def reference_n_step_advantage(
    *,
    episode: np.ndarray,
    frame: np.ndarray,
    length: np.ndarray,
    success: np.ndarray,
    returns: np.ndarray,
    values: np.ndarray,
    n: int,
    anchor_stride: int,
    step_penalty: float,
    failure_penalty: float,
) -> np.ndarray:
    """``A = sum of the next n rewards + V(s_{t+n}) - V(s_t)`` over anchor frames.

    Each step costs ``step_penalty`` and a failed episode's last labeled frame is worth
    ``-failure_penalty``. If the episode ends inside the window the advantage is the full Monte
    Carlo return minus ``V(s_t)``. If ``t + n`` is exactly the last frame the bootstrap is that
    frame's known value, never a prediction. Otherwise ``V`` comes from the anchor at ``t + n``,
    so ``n`` must be a multiple of ``anchor_stride``.
    """
    if n < 1 or n % anchor_stride:
        raise ValueError(f"n must be a positive multiple of the anchor stride {anchor_stride}.")
    episode, frame, length = (np.asarray(a, dtype=np.int64) for a in (episode, frame, length))
    returns, values = np.asarray(returns, np.float64), np.asarray(values, np.float64)
    failed = ~np.asarray(success, dtype=bool)
    index = {(int(e), int(t)): i for i, (e, t) in enumerate(zip(episode, frame))}
    advantage = np.empty(len(frame), dtype=np.float64)
    for i in range(len(frame)):
        last, target = int(length[i]) - 1, int(frame[i]) + n
        if target > last:
            advantage[i] = returns[i] - values[i]
        elif target == last:
            advantage[i] = -n * step_penalty - failure_penalty * failed[i] - values[i]
        else:
            advantage[i] = -n * step_penalty + values[index[(int(episode[i]), target)]] - values[i]
    return advantage


def test_agrees_with_an_independent_reference_implementation():
    table = episode_table([100, 65, 60, 33, 200], [True, False, False, True, True], seed=3)
    out = run(table)
    returns = out["monte_carlo_return"]
    reference = reference_n_step_advantage(
        episode=table["episode"], frame=table["frame"], length=table["length"], success=table["success"],
        returns=returns, values=table["value"], n=16, anchor_stride=STRIDE, step_penalty=STEP, failure_penalty=PENALTY,
    )
    np.testing.assert_allclose(out["advantage"], reference)


def test_perfect_value_gives_zero_advantage_for_every_chunk():
    table = episode_table([100, 65, 60], [True, False, True])
    table["value"] = run(table)["monte_carlo_return"]
    assert np.abs(run(table)["advantage"]).max() < 1e-9


def test_n_must_be_multiple_of_stride():
    with pytest.raises(ValueError):
        run(episode_table([100], [True]), n=10)


def test_chunk_phase_boundaries():
    frames = np.array([96, 112, 128, 144, 128, 112])
    length = np.array([300, 300, 300, 300, 130, 300])
    onset = np.array([128, 128, 128, 128, 128, np.nan])
    phase = chunk_phase(frames, length, 16, onset)
    assert phase.tolist() == [BEFORE, BEFORE, CROSSING, AFTER, CROSSING, NO_ONSET]


def test_chunk_phase_onset_inside_chunk_and_clipped_end():
    onset = np.array([130.0, 130.0, 130.0])
    assert chunk_phase(np.array([128, 112, 144]), np.array([400, 400, 400]), 16, onset).tolist() == [CROSSING, BEFORE, AFTER]
    assert chunk_phase(np.array([112]), np.array([120]), 16, np.array([128.0])).tolist() == [BEFORE]  # episode ends first


def test_phase_weights_default_and_override():
    phase = np.array([BEFORE, CROSSING, AFTER, NO_ONSET])
    assert phase_weights(phase).tolist() == [0.25, 1.0, 1.0, 1.0]
    assert phase_weights(phase, {"before": 0.5}).tolist() == [0.5, 1.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        phase_weights(phase, {"middle": 1.0})


def test_labeled_length_and_anchor_count():
    assert labeled_length({"success": True, "first_success_frame": 331, "length": 347}) == 332
    assert labeled_length({"success": False, "first_success_frame": 331, "length": 347}) == 347
    assert labeled_length({"success": True, "first_success_frame": None, "length": 347}) == 347
    assert anchor_count(65, 16) == 5 and anchor_count(64, 16) == 4


TASKS = ["A", "B"]
CONFIG = {
    "advantage": {"n_step": 16, "near_zero": 10.5},
    "chunk_weights": {"before": 0.25, "crossing": 1.0, "after": 1.0, "no_onset": 1.0},
    "critics": {"v": {}},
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
    return {"records": records, "episodes": None, "test": {3}, "stride": 16, "horizon": 16, "tasks": TASKS, "onsets": {"A": 32},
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
    return P


def test_label_frame_columns_and_phases():
    sources = {s["name"]: s for s in value_sources(CONFIG)}
    assert set(sources) == {"v"}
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
