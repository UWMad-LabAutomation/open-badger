from collections import Counter
from pathlib import Path

import pytest
import torch
from synthetic_lerobot import SYNTHETIC_EPISODE_LENGTHS, synthetic_value
from torch.utils.data import Dataset

from open_badger.data import (
    DatasetMetadata,
    build_delta_timestamps,
    open_lerobot_dataset,
)
from open_badger.training.training import build_training_dataloader

REAL_DATASET_ROOT = (
    Path(__file__).resolve().parents[2] / "datasets/community_dataset_v3/00ri/so100_test"
)


def episode_frames(episodes=None):
    selected = range(len(SYNTHETIC_EPISODE_LENGTHS)) if episodes is None else episodes
    return [
        (episode, frame)
        for episode in selected
        for frame in range(SYNTHETIC_EPISODE_LENGTHS[episode])
    ]


def test_build_delta_timestamps_converts_horizon_spacing_and_history():
    delta = build_delta_timestamps(
        {
            "action_horizon": 3,
            "action_spacing_seconds": 0.2,
            "observation_history_steps": 3,
        },
        fps=10,
        observation_keys=["observation.state", "observation.images.top"],
    )

    assert delta["action"] == pytest.approx([0.0, 0.2, 0.4])
    assert delta["observation.state"] == pytest.approx([-0.2, -0.1, 0.0])
    assert delta["observation.images.top"] == pytest.approx([-0.2, -0.1, 0.0])


def test_build_delta_timestamps_keeps_single_frame_observations_unwindowed():
    delta = build_delta_timestamps(
        {"action_horizon": 1}, fps=30, observation_keys=["observation.state"]
    )

    assert delta == {"action": [0.0]}


@pytest.mark.parametrize("spacing", [0.15, 0.0, -0.1])
def test_build_delta_timestamps_rejects_spacing_off_the_frame_grid(spacing):
    with pytest.raises(ValueError, match="multiple of the dataset frame period"):
        build_delta_timestamps(
            {"action_horizon": 2, "action_spacing_seconds": spacing},
            fps=10,
            observation_keys=(),
        )


def test_native_dataset_metadata_reflects_selected_episodes(synthetic_data_config):
    config = synthetic_data_config()
    config["source"]["episodes"] = [2, 0]
    dataset = open_lerobot_dataset(config)

    metadata = DatasetMetadata.from_lerobot(dataset)

    assert metadata.dataset_id == "test/synthetic"
    assert metadata.fps == 10
    assert metadata.total_episodes == 2
    assert metadata.total_frames == len(dataset) == 9
    assert metadata.action_feature.shape == (2,)
    assert metadata.state_feature.name == "observation.state"
    assert metadata.camera_keys == ()
    assert {"q01", "q99"} <= set(metadata.stats["action"])


def test_action_chunks_are_aligned_padded_and_never_cross_episodes(synthetic_data_config):
    horizon = 3
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=horizon))

    seen = []
    for item in dataset:
        episode = int(item["episode_index"])
        frame = int(item["frame_index"])
        length = SYNTHETIC_EPISODE_LENGTHS[episode]
        seen.append((episode, frame))

        assert item["action"].shape == (horizon, 2)
        assert item["action_is_pad"].dtype == torch.bool
        for step in range(horizon):
            target_frame = frame + step
            is_pad = target_frame >= length
            assert bool(item["action_is_pad"][step]) is is_pad
            # Padded steps repeat the episode's final action rather than reading
            # the next episode.
            expected_frame = min(target_frame, length - 1)
            assert item["action"][step, 0].item() == synthetic_value(episode, expected_frame) + 0.5
            assert item["action"][step, 1].item() == episode + 0.5
        assert item["observation.state"][0].item() == synthetic_value(episode, frame)
        assert item["task"] == f"task {episode}"

    # Every frame is retained, including each terminal observation.
    assert seen == episode_frames()
    for episode, length in enumerate(SYNTHETIC_EPISODE_LENGTHS):
        terminal = dataset[sum(SYNTHETIC_EPISODE_LENGTHS[: episode + 1]) - 1]
        assert int(terminal["frame_index"]) == length - 1
        assert terminal["action_is_pad"].tolist() == [False, True, True]


def test_action_spacing_selects_strided_future_frames(synthetic_data_config):
    dataset = open_lerobot_dataset(
        synthetic_data_config(action_horizon=3, action_spacing_seconds=0.2)
    )

    item = dataset[1]  # episode 0, frame 1 (length 5)

    assert item["action"][:, 0].tolist() == [1.5, 3.5, 4.5]
    assert item["action_is_pad"].tolist() == [False, False, True]


def test_observation_history_is_retrieved_oldest_first(synthetic_data_config):
    dataset = open_lerobot_dataset(
        synthetic_data_config(action_horizon=1, observation_history_steps=3)
    )

    first = dataset[0]
    later = dataset[3]

    assert first["observation.state"].shape == (3, 2)
    assert first["observation.state"][:, 0].tolist() == [0.0, 0.0, 0.0]
    assert first["observation.state_is_pad"].tolist() == [True, True, False]
    assert later["observation.state"][:, 0].tolist() == [1.0, 2.0, 3.0]
    assert later["observation.state_is_pad"].tolist() == [False, False, False]
    assert later["action"].shape == (1, 2)


def test_episode_filtering_keeps_absolute_indices_and_episode_windows(synthetic_data_config):
    config = synthetic_data_config(action_horizon=3)
    config["source"]["episodes"] = [2, 0]
    dataset = open_lerobot_dataset(config)

    items = list(dataset)

    assert [(int(i["episode_index"]), int(i["frame_index"])) for i in items] == episode_frames(
        [0, 2]
    )
    episode_two_start = sum(SYNTHETIC_EPISODE_LENGTHS[:2])
    assert int(items[5]["index"]) == episode_two_start
    assert items[5]["action"][:, 0].tolist() == [200.5, 201.5, 202.5]
    assert items[-1]["action"][:, 0].tolist() == [203.5, 203.5, 203.5]
    assert items[-1]["action_is_pad"].tolist() == [False, True, True]


@pytest.mark.parametrize("episodes", [[3], [-1], []])
def test_episode_filtering_rejects_missing_episodes(synthetic_data_config, episodes):
    config = synthetic_data_config()
    config["source"]["episodes"] = episodes

    with pytest.raises(ValueError, match="data.source.episodes"):
        open_lerobot_dataset(config)


def test_local_backend_requires_existing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata not found"):
        open_lerobot_dataset(
            {"source": {"backend": "local", "dataset_id": "x", "root": str(tmp_path)}}
        )


def loader_config(**loader):
    return {"loader": {"batch_size": 4, "num_workers": 0, **loader}}


def test_dataloader_shuffles_globally_and_reproducibly(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config())

    def epoch_indices(loader):
        return [int(index) for batch in loader for index in batch["index"]]

    loader = build_training_dataloader(dataset, loader_config(), seed=3)
    first_epoch = epoch_indices(loader)
    second_epoch = epoch_indices(loader)
    repeated = epoch_indices(build_training_dataloader(dataset, loader_config(), seed=3))
    sequential = epoch_indices(
        build_training_dataloader(dataset, loader_config(shuffle=False), seed=3)
    )

    assert sorted(first_epoch) == sequential == list(range(len(dataset)))
    assert first_epoch != sequential
    assert first_epoch != second_epoch
    assert first_epoch == repeated
    # Samples from different episodes mix within batches (not a local buffer).
    assert any(len(set(batch["episode_index"].tolist())) > 1 for batch in loader)


def test_multiworker_epoch_has_no_duplicate_or_missing_samples(synthetic_data_config):
    config = synthetic_data_config()
    config["source"]["episodes"] = [0, 2]
    dataset = open_lerobot_dataset(config)
    loader = build_training_dataloader(
        dataset,
        loader_config(batch_size=2, num_workers=2, persistent_workers=True),
        seed=0,
    )

    for _ in range(2):
        counts = Counter(int(index) for batch in loader for index in batch["index"])
        expected = {
            sum(SYNTHETIC_EPISODE_LENGTHS[:episode]) + frame
            for episode, frame in episode_frames([0, 2])
        }
        assert set(counts) == expected
        assert set(counts.values()) == {1}


def test_dataloader_collates_action_chunks_and_masks(synthetic_data_config):
    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=3))
    batch = next(iter(build_training_dataloader(dataset, loader_config(shuffle=False))))

    assert batch["action"].shape == (4, 3, 2)
    assert batch["action_is_pad"].shape == (4, 3)
    assert batch["observation.state"].shape == (4, 2)
    assert batch["task"] == ["task 0"] * 4


class FrameSupervision(Dataset):
    """Example of attaching per-frame RL targets without touching retrieval.

    Targets are keyed by LeRobot's absolute ``index`` column, which is stable
    under episode selection, shuffling, and worker sharding.
    """

    def __init__(self, dataset, targets):
        self.dataset = dataset
        self.targets = targets

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        item.update(self.targets[int(item["index"])])
        return item


def test_map_style_wrapper_keeps_supervision_aligned(synthetic_data_config):
    config = synthetic_data_config()
    config["source"]["episodes"] = [1, 2]
    dataset = open_lerobot_dataset(config)
    targets = {}
    for episode, frame in episode_frames():
        length = SYNTHETIC_EPISODE_LENGTHS[episode]
        targets[sum(SYNTHETIC_EPISODE_LENGTHS[:episode]) + frame] = {
            "success": torch.tensor(episode == 1),
            "mc_return": torch.tensor(float(frame - length)),
        }
    loader = build_training_dataloader(
        FrameSupervision(dataset, targets),
        loader_config(batch_size=3, num_workers=2),
        seed=5,
    )

    seen = 0
    for batch in loader:
        for episode, frame, success, mc_return in zip(
            batch["episode_index"].tolist(),
            batch["frame_index"].tolist(),
            batch["success"].tolist(),
            batch["mc_return"].tolist(),
            strict=True,
        ):
            assert success is (episode == 1)
            assert mc_return == frame - SYNTHETIC_EPISODE_LENGTHS[episode]
            seen += 1
    assert seen == len(dataset)


@pytest.mark.skipif(
    not (REAL_DATASET_ROOT / "meta/info.json").is_file(),
    reason="Local 00ri/so100_test dataset is not downloaded.",
)
def test_real_video_dataset_opens_with_native_chunks_and_terminal_padding():
    horizon = 10
    dataset = open_lerobot_dataset(
        {
            "source": {"backend": "local", "dataset_id": "local", "root": str(REAL_DATASET_ROOT), "episodes": [1]},
            "sampling": {"action_horizon": horizon},
        }
    )
    metadata = DatasetMetadata.from_lerobot(dataset)
    episode = dataset.meta.episodes[1]
    length = episode["dataset_to_index"] - episode["dataset_from_index"]

    first = dataset[0]
    terminal = dataset[len(dataset) - 1]
    raw = dataset.hf_dataset.select_columns(["action"])

    assert len(dataset) == length
    assert "observation.images.top" in metadata.camera_keys
    assert first["observation.images.top"].shape == (3, 480, 640)
    assert first["action"].shape == (horizon, metadata.action_feature.shape[0])
    assert torch.equal(first["action"], torch.stack([raw[i]["action"] for i in range(horizon)]))
    assert int(terminal["frame_index"]) == length - 1
    assert terminal["action_is_pad"].tolist() == [False] + [True] * (horizon - 1)
    assert torch.equal(terminal["action"], terminal["action"][:1].expand(horizon, -1))
