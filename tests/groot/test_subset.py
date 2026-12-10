import json

import pytest

from open_badger.groot.subset import (
    SubsetSpec,
    episodes_of,
    main,
    select_subset,
    summarize,
)

TASKS = ("A", "B")


def make_records(failures_test=8, failures_valid=8):
    records, index = {}, 0

    def add(task, source, success, split):
        nonlocal index
        records[index] = {"task": task, "source": source, "policy": "human" if source == "human" else "pol", "success": success,
                          "split": split, "source_episode_index": index + 1000, "length": 100, "layout_id": 1}
        index += 1

    for task in TASKS:
        for split, humans, wins, fails in (("train", 40, 40, 40), ("valid", 6, 6, failures_valid)):
            for _ in range(humans):
                add(task, "human", True, split)
            for _ in range(wins):
                add(task, "rollout", True, split)
            for _ in range(fails):
                add(task, "rollout", False, split)
        for _ in range(failures_test):
            add(task, "rollout", False, "train")
        for _ in range(4):
            add(task, "human", True, "train")
            add(task, "rollout", True, "train")
    test = {e for e, r in records.items() if r["task"] in TASKS and r["split"] == "train" and e >= 0 and e % 7 == 0}
    return records, test


def spec():
    return SubsetSpec(TASKS, human_successes=3, rollout_successes=4, failures=5, seed=1)


def test_counts_per_task_and_kind():
    records, test = make_records()
    manifest = select_subset(records, test, spec())
    for task in TASKS:
        rows = [e for e in manifest["episodes"] if e["task"] == task]
        assert sum(e["group"] == "success" and e["source"] == "human" for e in rows) == 3
        assert sum(e["group"] == "success" and e["source"] == "rollout" for e in rows) == 4
        assert sum(e["group"] == "failure" for e in rows) == 5
        assert all(records[e["episode"]]["success"] == (e["group"] == "success") for e in rows)
    assert len(episodes_of(manifest, ("success",))) == 14
    assert len(episodes_of(manifest)) == 24


def test_unseen_tiers_come_first_and_train_only_fills_the_gap():
    records, test = make_records(failures_test=0, failures_valid=3)
    manifest = select_subset(records, set(), SubsetSpec(TASKS, 1, 1, 5, 0))
    failures = [e for e in manifest["episodes"] if e["group"] == "failure" and e["task"] == "A"]
    assert [e["tier"] for e in failures].count("valid") == 3
    assert [e["tier"] for e in failures].count("train") == 2
    tiers = [e["tier"] for e in failures]
    assert tiers == sorted(tiers, key=("test", "valid", "train").index)


def test_test_tier_beats_valid():
    records, test = make_records()
    manifest = select_subset(records, test, spec())
    for e in manifest["episodes"]:
        if e["tier"] == "valid":
            same_kind = [x for x in records if records[x]["task"] == e["task"] and x in test
                         and records[x]["success"] == e["success"] and (records[x]["source"] == "human") == (e["source"] == "human")]
            chosen = {x["episode"] for x in manifest["episodes"]}
            assert all(x in chosen for x in same_kind)


def test_selection_is_deterministic_and_seeded():
    records, test = make_records()
    first = select_subset(records, test, spec())
    assert first == select_subset(records, test, spec())
    assert first != select_subset(records, test, SubsetSpec(TASKS, 3, 4, 5, seed=2))


def test_not_enough_episodes_raises():
    records, test = make_records()
    with pytest.raises(ValueError, match="available"):
        select_subset(records, test, SubsetSpec(TASKS, 3, 4, 500, 0))


def test_manifest_keeps_the_source_episode_index():
    records, test = make_records()
    manifest = select_subset(records, test, spec())
    assert all(e["source_episode"] == e["episode"] + 1000 for e in manifest["episodes"])
    assert summarize(manifest["episodes"])["A"]["episodes"] == 12


def test_cli_writes_the_manifest(tmp_path):
    records, test = make_records()
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"episodes": {str(k): v for k, v in records.items()}}))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test_episodes": sorted(test)}))
    out = tmp_path / "subset.json"
    argv = ["--outcomes", str(outcomes), "--split", str(split), "--output", str(out), "--tasks", *TASKS,
            "--human-successes", "3", "--rollout-successes", "4", "--failures", "5"]
    assert main(argv) == 0
    assert len(json.loads(out.read_text())["episodes"]) == 24
