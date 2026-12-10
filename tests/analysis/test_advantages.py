import numpy as np
import pytest

from open_badger.analysis.advantages import (
    AFTER,
    BEFORE,
    CROSSING,
    NO_ONSET,
    TERMINAL_EXACT,
    TERMINAL_SHORT,
    ChunkPool,
    anchor_count,
    chunk_phase,
    labeled_length,
    nstep_advantages,
    phase_weights,
)
from open_badger.training.critic_evaluation import n_step_advantage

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


def test_agrees_with_existing_n_step_advantage():
    table = episode_table([100, 65, 60, 33, 200], [True, False, False, True, True], seed=3)
    out = run(table)
    returns = out["monte_carlo_return"]
    reference = n_step_advantage(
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


def test_pool_samples_same_task_other_episode_and_matches_frames():
    tasks = np.repeat([0, 1], 12)
    episodes = np.tile(np.repeat([0, 1, 2], 4), 2) + np.repeat([0, 10], 12)
    frames = np.tile([0, 16, 32, 48], 6)
    pool = ChunkPool(tasks, episodes, frames, seed=1)
    for _ in range(20):
        picks = pool.any_frame([0, 1], [0, 10])
        assert tasks[picks].tolist() == [0, 1] and episodes[picks[0]] != 0 and episodes[picks[1]] != 10
        matched = pool.frame_matched([0, 1], [32, 16], [1, 11])
        assert tasks[matched].tolist() == [0, 1]
        assert frames[matched].tolist() == [32, 16]
        assert episodes[matched[0]] != 1 and episodes[matched[1]] != 11


def test_frame_matched_falls_back_to_nearest_frame():
    pool = ChunkPool(np.zeros(4, int), np.array([0, 1, 1, 1]), np.array([0, 0, 16, 32]), seed=0)
    assert pool.frame_matched([0], [48], [0]).tolist() == [3]
    assert pool.frame_matched([0], [16], [1]).tolist() == [0]  # only episode 0 is allowed
