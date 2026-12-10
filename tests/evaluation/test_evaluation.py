from types import SimpleNamespace

import numpy as np
import pytest
import torch
from latent_critic_fixtures import (
    CAMERAS,
    EMBED,
    HISTORY,
    HORIZON,
    TOKENS,
    make_critic,
)
from torch.utils.data import Dataset, Subset

from open_badger.evaluation import factorized as eval_script
from open_badger.evaluation import sensitivity as action_script
from open_badger.evaluation.metrics import (
    ActionPool,
    advantage_summary,
    auroc,
    monte_carlo_advantage,
    n_step_advantage,
)
from open_badger.evaluation.value import (
    generalization_gap,
    phase_tables,
    summarize,
    tables,
)

TASKS = ["A", "B"]


def predictions():
    # 8 anchors: task A (onset-less B is phase -1). Autonomous flags, outcomes, phases and errors are set by hand.
    return {
        "episode": np.array([0, 0, 1, 1, 2, 2, 3, 3]),
        "frame": np.array([0, 16, 0, 16, 0, 16, 0, 16]),
        "task": np.array([0, 0, 0, 0, 0, 0, 1, 1]),
        "success": np.array([True, True, False, False, True, True, True, False]),
        "autonomous": np.array([True, True, True, True, False, False, True, True]),
        "phase": np.array([0, 2, 0, 2, 0, 2, -1, -1]),
        "cross_entropy": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        "abs_return_error": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]),
        "return": np.full(8, -100.0), "accuracy": np.ones(8), "expected_abs_bin_error": np.arange(1.0, 9.0) * 2,
        "mean_abs_bin_error": np.ones(8), "pred_success_mass": np.full(8, 0.5), "length": np.full(8, 32),
    }


def test_summary_is_the_mean_over_the_selected_anchors():
    P = predictions()
    row = summarize(P, P["autonomous"] & (P["task"] == 0), support=2100.0)
    assert row["anchors"] == 4 and row["episodes"] == 2 and row["cross_entropy"] == 2.5
    assert row["expected_return_mae"] == 25.0 and row["support_normalized_return_mae"] == pytest.approx(25.0 / 2100)
    assert summarize(P, np.zeros(8, bool), 1.0) is None


def test_phase_tables_split_autonomous_anchors_by_task_phase_and_outcome():
    rows = phase_tables(predictions(), TASKS, 2100.0, "valid")
    find = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    (post_success,) = find(level="task", task="A", phase="post", outcome="success")
    assert post_success["anchors"] == 1 and post_success["expected_abs_bin_error"] == 4.0   # anchor 1 only (anchor 5 is human)
    (post_failure,) = find(level="task", task="A", phase="post", outcome="failure")
    assert post_failure["expected_abs_bin_error"] == 8.0
    (pooled,) = find(level="pooled", phase="post", outcome="all")
    assert pooled["anchors"] == 2 and pooled["expected_abs_bin_error"] == 6.0 and pooled["cross_entropy"] == 3.0
    (macro,) = find(level="macro", phase="post", outcome="all")
    assert macro["expected_abs_bin_error"] == 6.0
    assert not find(task="B") and not find(phase="transition")


def test_generalization_gap_is_held_out_minus_train_for_matching_subsets_and_tasks():
    held, train = predictions(), predictions()
    train["cross_entropy"] = train["cross_entropy"] - 0.5
    gap = generalization_gap(tables(held, TASKS, 1.0, "valid"), tables(train, TASKS, 1.0, "train"))
    pooled = [r for r in gap if r["level"] == "overall" and r["subset"] == "all"][0]
    assert pooled["cross_entropy_gap"] == pytest.approx(0.5) and pooled["expected_return_mae_gap"] == 0.0
    assert {r["task"] for r in gap if r["level"] == "per_task"} == {"A", "B"}


def test_auroc_handles_ties_and_missing_classes():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert auroc([0.1, 0.2], [1, 1]) is None

@pytest.mark.parametrize("success", [True, False])
def test_n_step_advantage_is_zero_for_a_perfect_value_function(success):
    table = episode_table(100, success)
    for n in (16, 32, 96, 160):
        advantage = n_step_advantage(
            **table, values=table["returns"], n=n, anchor_stride=16, step_penalty=1.0, failure_penalty=1200.0
        )
        assert np.allclose(advantage, 0.0)
    assert np.allclose(monte_carlo_advantage(table["returns"], table["returns"]), 0.0)

def test_n_step_advantage_never_bootstraps_past_or_onto_the_terminal_frame():
    table = episode_table(97, False)  # last labeled frame is 96, an anchor
    values = table["returns"].copy()
    values[-1] = 1e9  # the model's prediction at the terminal frame must never be used
    kwargs = dict(n=48, anchor_stride=16, step_penalty=1.0, failure_penalty=1200.0)
    advantage = n_step_advantage(**table, values=values, **kwargs)
    steady = n_step_advantage(**table, values=table["returns"], **kwargs)
    # t=48 reaches the terminal frame exactly: its bootstrap is the known -penalty, not values[-1].
    index = list(table["frame"]).index(48)
    assert advantage[index] == steady[index] == 0.0
    # Anchors whose window ends inside the episode do read the value at t + n.
    assert advantage[0] == pytest.approx(-48.0 + values[3] - values[0])
    # Windows that overrun the episode fall back to the Monte Carlo return.
    over = list(table["frame"]).index(64)
    assert advantage[over] == pytest.approx(table["returns"][over] - values[over])
    with pytest.raises(ValueError):
        n_step_advantage(**table, values=values, n=20, anchor_stride=16, step_penalty=1.0, failure_penalty=1.0)

def test_n_step_advantage_uses_the_step_penalty_and_a_success_terminal_value_of_zero():
    table = episode_table(65, True)  # last frame 64
    table["returns"] = -2.0 * (64 - table["frame"])
    values = np.zeros(len(table["frame"]))
    advantage = n_step_advantage(**table, values=values, n=64, anchor_stride=16, step_penalty=2.0, failure_penalty=50.0)
    assert advantage[0] == -128.0  # reaches the terminal exactly: 64 steps at -2 plus a terminal value of 0

def test_advantage_summary_reports_signal_fractions():
    summary = advantage_summary(np.array([-30.0, -1.0, 0.0, 2.0, 50.0]), near_zero=5.0)
    assert summary["positive_fraction"] == 0.4
    assert summary["near_zero_fraction"] == 0.6
    assert summary["count"] == 5 and summary["p50"] == 0.0
    assert advantage_summary(np.array([]), 1.0) == {}

def test_action_pool_swaps_in_chunks_of_the_same_task_from_other_episodes():
    actions = torch.arange(6.0).repeat_interleave(2 * 3).view(6, 2, 3)
    pool = ActionPool(actions, torch.zeros(6, 2, dtype=torch.bool), torch.tensor([0, 0, 0, 1, 1, 1]),
                      torch.tensor([10, 10, 11, 20, 21, 21]), seed=1)
    for _ in range(20):
        chunk, pad = pool.sample(torch.tensor([0, 1]), torch.tensor([10, 21]))
        assert chunk[0, 0, 0].item() == 2.0  # the only task-0 chunk from an episode other than 10
        assert chunk[1, 0, 0].item() == 3.0  # the only task-1 chunk outside episode 21
        assert pad.shape == (2, 2)

def test_evaluation_reports_for_a_tiny_critic(tmp_path):
    model = make_critic(tmp_path).eval()
    anchors = len(FakeAnchors())
    failures = sum(not item["success"].item() for item in FakeAnchors().items)
    predictions = eval_script.collect_predictions(
        model, fake_groups(), LOADER, state_model=None, marginal_samples=2, seed=0
    )
    assert len(predictions["frame"]) == anchors and predictions["success"].dtype == bool
    tasks = list(model.task_names)
    duration = eval_script.duration_report(predictions, model, tasks)
    assert duration["cross_entropy"] > 0 and set(duration["per_task_expected_duration_mae"]) == {"A", "B"}
    outcome = eval_script.outcome_report(predictions, tasks)
    assert 0 <= outcome["auroc"] <= 1
    assert outcome["actual_failure_rate"] == pytest.approx(failures / anchors)
    assert set(outcome["per_task"]) == {"A", "B"} and outcome["by_progress_stage"]
    penalties = [0.0, 300.0, 1200.0]
    reconstruction = eval_script.reconstruction_report(predictions, model, tasks, penalties)
    assert set(reconstruction) == {"bucket_width", "C0", "C300", "C1200"}
    label, source, notes = eval_script.state_value_source(predictions, 1200.0, model)
    assert label == "marginalized_q" and "marginalized_q" in notes
    advantage = eval_script.advantage_report(
        predictions, model, tasks, penalties, source=source, n_steps=[16, 32],
        anchor_stride=16, near_zero=12.0,
    )
    assert {"monte_carlo", "q_minus_v", "n_step_16", "n_step_32"} == set(advantage["C300"])
    assert advantage["C300"]["monte_carlo"]["outcome"]["failure"]["count"] == failures
    flat = eval_script.scalar_metrics({"reconstruction": reconstruction, "advantage": advantage}, 1200.0)
    assert any("/advantage/C1200/monte_carlo/task/A/" in key for key in flat)
    assert not any("/advantage/C300/" in key and "/task/" in key for key in flat)

def test_a_perfect_predictor_has_zero_reconstruction_error_for_every_penalty():
    model = SimpleNamespace(duration_config=SimpleNamespace(step_penalty=1.0), return_bucket_width=lambda: 12.0)
    steps = np.array([0.0, 10.0, 300.0, 40.0])
    success = np.array([True, True, False, False])
    predictions = {
        "dur_return": -steps, "p_fail": (~success).astype(float), "steps": steps, "success": success,
        "task": np.array([0, 0, 1, 1]),
    }
    report = eval_script.reconstruction_report(predictions, model, ["A", "B"], [0.0, 1200.0, 2400.0])
    for key in ("C0", "C1200", "C2400"):
        assert report[key]["prob"]["mae"] == 0.0 and report[key]["hard"]["mae"] == 0.0
    assert report["C2400"]["mean_true_return"] < report["C0"]["mean_true_return"]

def test_action_sensitivity_distinguishes_actions_used_from_ignored(tmp_path):
    model = make_critic(tmp_path, dropout=0.0).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    change, base = action_script.measure(model, fake_groups(), LOADER, penalty=1200.0, scale=0.05, seed=0)
    report = action_script.report_for(change, base, list(model.task_names))
    assert set(change) == {"shuffled", "zeroed", "noised", "original"}
    for kind in ("shuffled", "zeroed", "noised"):
        for name in ("expected_duration", "failure_probability", "reconstructed_return", "future_latents"):
            assert report[kind][name]["abs"]["mean"] > 0
            assert set(report[kind][name]["per_task"]) == {"A", "B"}
    assert report["original"]["return_mae"] > 0 and report["reference"]["expected_duration_std"] > 0


def episode_table(length, success, stride=16):
    frames = np.arange(0, length, stride)
    last = length - 1
    steps = last - frames
    returns = -steps.astype(float) - (0.0 if success else 1200.0)
    return dict(
        episode=np.zeros(len(frames), dtype=int), frame=frames, length=np.full(len(frames), length),
        success=np.full(len(frames), success), returns=returns,
    )

class FakeAnchors(Dataset):
    """Every anchor (stride 16) of a few episodes, shaped like LatentWindowDataset's items."""

    EPISODES = [(40, 0, True), (33, 1, False), (70, 0, False), (20, 1, True), (50, 0, True), (17, 1, False)]

    def __init__(self, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.items = []
        for episode, (length, task, success) in enumerate(self.EPISODES):
            for frame in range(0, length, 16):
                steps = frame + torch.arange(HORIZON)
                self.items.append({
                    "latents": torch.randn(CAMERAS, TOKENS, EMBED, generator=generator).bfloat16(),
                    "future_latents": torch.randn(CAMERAS, TOKENS, EMBED, generator=generator).bfloat16(),
                    "future_valid": torch.tensor(frame + HORIZON <= length - 1),
                    "observation.state": torch.randn(HISTORY, 3, generator=generator),
                    "action": torch.randn(HORIZON, 2, generator=generator),
                    "action_is_pad": steps > length - 1,
                    "task_id": torch.tensor(task),
                    "success": torch.tensor(success),
                    "steps_remaining": torch.tensor(float(length - 1 - frame)),
                    "episode_length": torch.tensor(length),
                    "episode_index": torch.tensor(episode),
                    "frame_index": torch.tensor(frame),
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def action_chunk(self, index):
        item = self.items[index]
        return item["action"], item["action_is_pad"], int(item["task_id"]), int(item["episode_index"])

def fake_groups():
    base = FakeAnchors()
    half = len(base) // 2
    return {"first": Subset(base, range(half)), "second": Subset(base, range(half, len(base)))}

LOADER = {"batch_size": 5, "num_workers": 0}
