import json

import pytest

from open_badger.sim import stats


def row(policy, task, episode, success, split="train", step=10):
    return {"policy": policy, "task": task, "episode": episode, "split": split, "success": success,
            "first_success_step": step if success else None}


def test_wilson_interval_matches_known_values():
    lo, hi = stats.wilson(15, 30)
    assert lo == pytest.approx(0.3315, abs=1e-3) and hi == pytest.approx(0.6685, abs=1e-3)
    assert stats.wilson(0, 10)[0] == pytest.approx(0.0) and stats.wilson(10, 10)[1] == pytest.approx(1.0)


def test_mcnemar_exact_p():
    assert stats.mcnemar_p(0, 0) == 1.0
    assert stats.mcnemar_p(0, 6) == pytest.approx(2 / 64)
    assert stats.mcnemar_p(3, 3) == 1.0


def test_paired_comparison_counts_discordant_scenes():
    base = [row("a", "T", e, e < 5) for e in range(10)]
    new = [row("b", "T", e, e < 8) for e in range(10)]

    result = stats.paired(base, new)

    assert (result["scenes"], result["only_baseline"], result["only_policy"]) == (10, 0, 3)
    assert result["macro_difference"] == pytest.approx(0.3)


def test_macro_rate_weights_tasks_equally():
    rows = [row("a", "T1", e, True) for e in range(10)] + [row("a", "T2", e, e < 1) for e in range(2)]
    assert stats.macro(rows)["rate"] == pytest.approx((1.0 + 0.5) / 2)


def test_report_reads_results_and_keeps_the_last_row_per_scene(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a/results-0.jsonl").write_text("\n".join(json.dumps(row("a", "T", e, False)) for e in range(4)) + "\n"
                                                + json.dumps(row("a", "T", 0, True)) + "\n")
    (tmp_path / "b/results-0.jsonl").write_text("\n".join(json.dumps(row("b", "T", e, True)) for e in range(4)) + "\n")

    assert stats.main(["--results-dir", str(tmp_path), "--baseline", "a"]) == 0

    report = json.loads((tmp_path / "report.json").read_text())
    cells = {c["policy"]: c for c in report["cells"]}
    assert cells["a"]["successes"] == 1 and cells["b"]["successes"] == 4
    assert report["paired"][0]["only_policy"] == 3
    assert "| b vs a |" in (tmp_path / "report.md").read_text()
