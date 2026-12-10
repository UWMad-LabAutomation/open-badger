import numpy as np
import pandas as pd
import pytest

from open_badger.groot.labels import (
    NEGATIVE,
    POSITIVE,
    load_anchor_table,
    make_labels,
    propose_thresholds,
)
from open_badger.groot.subset import SubsetSpec, select_subset

ONSETS = {"A": 32.0, "B": np.nan}


def table():
    rows = []
    for episode, (task, source, success, length) in enumerate([("A", "human", True, 80), ("A", "rollout", False, 96), ("B", "rollout", True, 48)]):
        for frame in range(0, length, 16):
            rows.append({
                "value_source": "state_value", "episode": episode, "task": task, "source": source, "split": "test", "anchor_frame": frame,
                "labeled_length": length, "onset": ONSETS[task], "advantage": float(frame - 40 + 10 * episode),
                "outcome": "success" if success else "failure", "chunk_phase": "x",
            })
    return pd.DataFrame(rows)


def manifest():
    return {"episodes": [
        {"episode": 0, "source_episode": 7, "task": "A", "group": "success", "tier": "test", "source": "human"},
        {"episode": 1, "source_episode": 8, "task": "A", "group": "failure", "tier": "test", "source": "rollout"},
        {"episode": 2, "source_episode": 9, "task": "B", "group": "success", "tier": "valid", "source": "rollout"},
    ]}


def anchors(tmp_path):
    path = tmp_path / "labels.parquet"
    table().to_parquet(path)
    return load_anchor_table(path, manifest())


def test_anchor_table_joins_the_manifest(tmp_path):
    joined = anchors(tmp_path)
    assert len(joined) == 5 + 6 + 3
    assert set(joined.source_episode) == {7, 8, 9}
    assert set(joined.group) == {"success", "failure"}


def test_missing_episode_raises(tmp_path):
    path = tmp_path / "labels.parquet"
    table().query("episode != 2").to_parquet(path)
    with pytest.raises(ValueError, match="no advantage rows"):
        load_anchor_table(path, manifest())


def test_threshold_label_with_per_task_epsilon_and_forced_human_positive(tmp_path):
    joined = anchors(tmp_path)
    labels = make_labels(joined, {"A": 20.0, "B": 0.0})
    rollout_a = labels[(labels.task == "A") & (labels.source == "rollout")]
    assert (rollout_a.label == (rollout_a.advantage > 20.0)).all()
    assert (labels[labels.source == "human"].label == POSITIVE).all()
    unforced = make_labels(joined, {"A": 1e9, "B": 0.0}, force_human_positive=False)
    assert (unforced[unforced.source == "human"].label == NEGATIVE).all()


def test_unset_epsilon_refuses(tmp_path):
    with pytest.raises(ValueError, match="thresholds are not set"):
        make_labels(anchors(tmp_path), {"A": 0.0, "B": None})


def test_divergence_weights_follow_the_chunk_position(tmp_path):
    labels = make_labels(anchors(tmp_path), {"A": 0.0, "B": 0.0})
    a = labels[labels.task == "A"].set_index(["episode", "anchor_frame"])
    assert a.loc[(0, 0), "weight"] == 0.25 and a.loc[(0, 0), "chunk_phase"] == "before"
    assert a.loc[(0, 16), "weight"] == 0.25
    assert a.loc[(0, 32), "weight"] == 1.0
    assert a.loc[(0, 48), "chunk_phase"] == "after"
    assert (labels[labels.task == "B"].weight == 1.0).all()
    assert (labels[labels.task == "B"].chunk_phase == "no_onset").all()


def test_chunk_crossing_the_onset_is_not_down_weighted(tmp_path):
    joined = anchors(tmp_path)
    joined.loc[joined.task == "A", "onset"] = 40.0
    a = make_labels(joined, {"A": 0.0, "B": 0.0}).query("task == 'A' and episode == 0").set_index("anchor_frame")
    assert a.loc[32, "chunk_phase"] == "crossing" and a.loc[32, "weight"] == 1.0
    assert a.loc[16, "chunk_phase"] == "before"


def test_recap_and_recap_plus_share_labels_and_only_weights_differ(tmp_path):
    joined = anchors(tmp_path)
    plus = make_labels(joined, {"A": 5.0, "B": 5.0})
    plain = make_labels(joined, {"A": 5.0, "B": 5.0}, weights={"before": 1.0})
    assert (plus.label == plain.label).all() and (plus.advantage == plain.advantage).all()
    assert (plain.weight == 1.0).all() and (plus.weight < 1.0).any()


def test_threshold_proposals_hit_the_requested_positive_fraction():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({
        "task": "A", "source": "rollout", "group": rng.choice(["success", "failure"], 400), "advantage": rng.normal(0, 30, 400),
        "chunk_phase": rng.choice(["before", "after"], 400),
    })
    proposal = propose_thresholds(rows, (0.4,))
    assert abs(proposal.rollout_positive.iloc[0] - 0.4) < 0.01
    assert proposal.target_positive.iloc[0] == 0.4


def test_subset_manifest_feeds_the_label_table(tmp_path):
    records = {i: {"task": "A", "source": "rollout", "policy": "p", "success": i % 2 == 0, "split": "valid", "source_episode_index": i, "length": 50}
               for i in range(20)}
    chosen = select_subset(records, set(), SubsetSpec(("A",), 0, 3, 3, 0))
    assert len(chosen["episodes"]) == 6
