import pytest
import torch

from open_badger.data import AnchorFrameDataset, ReturnConfig, open_lerobot_dataset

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


def frames(synthetic_data_config, episodes=None, records=RECORDS):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0), episodes=episodes)
    return AnchorFrameDataset(
        dataset, OUTCOMES, VALUE_CONFIG, config=CONFIG, terminal_frames=TERMINALS,
        records=records, task_names=["A", "B"], anchor_stride=2,
    )


def test_anchors_are_every_stride_th_labeled_frame_of_each_episode(synthetic_data_config):
    dataset = frames(synthetic_data_config)

    anchors = [(int(dataset[i]["episode_index"]), int(dataset[i]["frame_index"])) for i in range(len(dataset))]

    assert anchors == [(0, 0), (0, 2), (1, 0), (1, 2), (1, 4), (1, 6), (2, 0), (2, 2)]
    tasks, anchor_frames = dataset.anchor_table()
    assert anchor_frames.tolist() == [0, 2, 0, 2, 4, 6, 0, 2] and tasks.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert dataset.anchor_episodes() == [0, 0, 1, 1, 1, 1, 2, 2]


def test_each_item_is_the_anchor_frame_with_its_labels(synthetic_data_config):
    dataset = frames(synthetic_data_config)
    item = dataset[3]  # episode 1, frame 2

    assert item["observation.state"][0].item() == 102.0
    assert item["task_id"].item() == 0 and item["episode_length"].item() == 7
    assert item["steps_remaining"].item() == 4.0
    assert item["return"].item() == -4.0 - 600.0 and not item["success"]
    assert item["return_class"].item() == round(604.0 / 1800.0 * 200)


def test_a_success_ends_at_its_first_success_frame(synthetic_data_config):
    dataset = frames(synthetic_data_config)

    assert dataset[1]["episode_length"].item() == 4  # episode 0 is labeled up to frame 3
    assert dataset[1]["return"].item() == -(4 - 1 - 2)


def test_a_subset_of_episodes_reads_its_own_frames(synthetic_data_config):
    dataset = frames(synthetic_data_config, episodes=[1, 2])

    states = [dataset[i]["observation.state"][0].item() for i in range(len(dataset))]

    assert states == [100.0, 102.0, 104.0, 106.0, 200.0, 202.0]


def test_unknown_tasks_and_strides_are_rejected(synthetic_data_config):
    with pytest.raises(ValueError, match="not in input.task_names"):
        frames(synthetic_data_config, records={**RECORDS, 2: {**RECORDS[2], "task": "C"}})
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=0))
    with pytest.raises(ValueError, match="stride"):
        AnchorFrameDataset(
            dataset, OUTCOMES, VALUE_CONFIG, config=CONFIG, terminal_frames=TERMINALS,
            records=RECORDS, task_names=["A", "B"], anchor_stride=0,
        )
