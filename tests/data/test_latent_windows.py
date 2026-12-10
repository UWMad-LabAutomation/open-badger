import json

import numpy as np
import pytest
import torch

from open_badger.data import (
    LatentCache,
    LatentWindowDataset,
    ReturnConfig,
    clip_end_frames,
    open_lerobot_dataset,
    read_frame_columns,
)
from open_badger.data import critic_split as prepare_critic_split
from open_badger.training.datasets import held_out_test_episodes, split_validation

VALUE_CONFIG = {"num_bins": 201, "step_penalty": 1.0, "failure_penalty": 600.0, "max_episode_length": 1200}
CONFIG = ReturnConfig.from_mapping(VALUE_CONFIG)
# Synthetic episodes have 5, 7 and 4 frames; episode 0 succeeds at frame 3.
OUTCOMES = {0: True, 1: False, 2: True}
TERMINALS = {0: 3, 1: None, 2: None}
RECORDS = {
    0: {"success": True, "task": "B", "source": "human", "split": "train"},
    1: {"success": False, "task": "A", "source": "rollout", "split": "train"},
    2: {"success": True, "task": "A", "source": "rollout", "split": "valid"},
}
SETTINGS = {"history_steps": 2, "history_stride": 2, "horizon": 3, "anchor_stride": 2}
CAMERAS = ["cam_a", "cam_b"]


def test_clip_end_frames_share_future_clips_with_later_anchors():
    assert clip_end_frames(4, 2, 3) == [0, 2, 3]
    assert clip_end_frames(7, 2, 3) == [0, 2, 3, 4, 5, 6]
    assert clip_end_frames(32, 16, 16) == [0, 16]


def make_cache(tmp_path, lengths):
    """Clip ending at frame f of episode e holds the value 100 * e + f."""
    LatentCache.write_meta(tmp_path, {**SETTINGS, "camera_keys": CAMERAS})
    cache = LatentCache(tmp_path)
    for episode, length in lengths.items():
        frames = clip_end_frames(length, SETTINGS["anchor_stride"], SETTINGS["horizon"])
        values = torch.tensor([100.0 * episode + f for f in frames])
        cache.write_episode(episode, values.view(-1, 1, 1, 1).expand(-1, 2, 3, 4))
    return LatentCache(tmp_path)


@pytest.fixture
def windows(synthetic_data_config, tmp_path):
    def make(load_future=True):
        dataset = open_lerobot_dataset(synthetic_data_config())
        return LatentWindowDataset(
            dataset, OUTCOMES, VALUE_CONFIG, config=CONFIG, terminal_frames=TERMINALS,
            records=RECORDS, task_names=["A", "B"],
            columns=read_frame_columns(dataset.root, ("observation.state", "action")),
            cache=make_cache(tmp_path, {0: 4, 1: 7, 2: 4}), load_future=load_future, **SETTINGS,
        )

    return make


def find(dataset, episode, frame):
    for i in range(len(dataset)):
        item = dataset[i]
        if item["episode_index"] == episode and item["frame_index"] == frame:
            return item
    raise AssertionError(f"No anchor {episode}/{frame}.")


def test_anchors_cover_the_grid_up_to_the_first_success(windows):
    dataset = windows()
    anchors = [(int(dataset[i]["episode_index"]), int(dataset[i]["frame_index"])) for i in range(len(dataset))]
    assert anchors == [(0, 0), (0, 2), (1, 0), (1, 2), (1, 4), (1, 6), (2, 0), (2, 2)]


def test_history_repeats_the_first_frame_and_labels_match_the_anchor(windows):
    item = find(windows(), 1, 2)
    assert item["observation.state"][:, 0].tolist() == [100.0, 102.0]
    assert item["latents"].dtype == torch.bfloat16 and item["latents"].shape == (2, 3, 4)
    assert item["latents"].float().unique().tolist() == [102.0]
    assert item["return"].item() == -(7 - 1 - 2) - 600.0
    assert item["task_id"].item() == 0
    assert find(windows(), 1, 0)["observation.state"][:, 0].tolist() == [100.0, 100.0]


def test_actions_past_the_labeled_end_are_padded(windows):
    item = find(windows(), 0, 2)
    assert item["action_is_pad"].tolist() == [False, False, True]
    assert item["action"][:2, 0].tolist() == [2.5, 3.5]
    assert find(windows(), 1, 2)["action"][:, 0].tolist() == [102.5, 103.5, 104.5]


def test_future_clip_is_valid_only_inside_the_labeled_episode(windows):
    inside = find(windows(), 1, 2)
    assert inside["future_valid"] and inside["future_latents"].float().unique().tolist() == [105.0]
    outside = find(windows(), 1, 4)
    assert not outside["future_valid"] and not outside["future_latents"].float().any()
    assert "future_latents" not in windows(load_future=False)[0]


def test_cache_rejects_other_settings_and_unknown_tasks(windows, tmp_path):
    cache = make_cache(tmp_path / "c", {})
    with pytest.raises(ValueError, match="horizon"):
        cache.check({**SETTINGS, "horizon": 4})
    with pytest.raises(ValueError, match="different settings"):
        LatentCache.write_meta(tmp_path / "c", {**SETTINGS, "camera_keys": ["x"]})
    with pytest.raises(ValueError, match="not in input.task_names"):
        records = {**RECORDS, 2: {**RECORDS[2], "task": "C"}}
        dataset = windows().dataset
        LatentWindowDataset(
            dataset, OUTCOMES, VALUE_CONFIG, config=CONFIG, terminal_frames=TERMINALS,
            records=records, task_names=["A", "B"], columns={"observation.state": None, "action": None},
            cache=cache, **SETTINGS,
        )


def test_validation_groups_by_task_and_outcome():
    groups = split_validation(
        {"validation": {"episodes": [0, 1, 2], "group_by": "task"}}, [0, 1, 2, 3], OUTCOMES, RECORDS
    )
    assert groups == {"B/success": [0], "A/success": [2], "A/failure": [1]}


def test_validation_groups_by_task_source_and_outcome():
    groups = split_validation(
        {"validation": {"episodes": [0, 1, 2], "group_by": "task_source"}}, [0, 1, 2, 3], OUTCOMES, RECORDS
    )
    assert groups == {"B/human/success": [0], "A/rollout/success": [2], "A/rollout/failure": [1]}
    unknown = {**RECORDS, 1: {**RECORDS[1], "source": None}}
    with pytest.raises(ValueError, match="no known source"):
        split_validation({"validation": {"episodes": [0, 1, 2], "group_by": "task_source"}}, [0, 1, 2, 3], OUTCOMES, unknown)


def test_anchor_table_lists_task_and_frame_of_every_anchor(windows):
    tasks, frames = windows().anchor_table()
    assert frames.tolist() == [0, 2, 0, 2, 4, 6, 0, 2] and tasks.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_test_split_is_stratified_and_excluded(tmp_path):
    records = {
        e: {"success": e % 2 == 0, "task": "T", "source": "rollout", "split": "train"} for e in range(20)
    }
    records[99] = {"success": True, "task": "T", "source": "rollout", "split": "valid"}
    test = prepare_critic_split.select_test_episodes(records, fraction=0.2, seed=0)
    assert len(test) == 4 and sum(e % 2 == 0 for e in test) == 2 and 99 not in test
    assert test == prepare_critic_split.select_test_episodes(records, fraction=0.2, seed=0)

    path = tmp_path / "split.json"
    path.write_text(json.dumps({"test_episodes": test}))
    assert held_out_test_episodes({"split": {"path": str(path)}}) == test
    assert held_out_test_episodes({}) == []


def test_quantile_stats_use_only_the_given_frames():
    columns = {"x": np.arange(20, dtype=np.float32).reshape(10, 2)}
    stats = prepare_critic_split.quantile_stats(columns, {0: (0, 3)})
    assert stats["x"]["q99"][0] < 4.0 + 1e-6


def test_cache_reads_hold_no_open_files(tmp_path):
    import os

    cache = make_cache(tmp_path, {e: 7 for e in range(50)})
    frames = clip_end_frames(7, SETTINGS["anchor_stride"], SETTINGS["horizon"])
    before = len(os.listdir("/proc/self/fd"))
    for episode in range(50):
        for frame in frames:
            expected = np.load(cache.episode_path(episode))[frames.index(frame)]
            assert np.array_equal(cache.read(episode, frame, frames).view(torch.int16).numpy(), expected)
    assert len(os.listdir("/proc/self/fd")) == before
