import numpy as np
import pytest

from open_badger.evaluation import (
    advantage_summary,
    auroc,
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


def test_advantage_summary_reports_signal_fractions():
    summary = advantage_summary(np.array([-30.0, -1.0, 0.0, 2.0, 50.0]), near_zero=5.0)
    assert summary["positive_fraction"] == 0.4
    assert summary["near_zero_fraction"] == 0.6
    assert summary["count"] == 5 and summary["p50"] == 0.0
    assert advantage_summary(np.array([]), 1.0) == {}

