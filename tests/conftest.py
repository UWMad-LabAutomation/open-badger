from pathlib import Path

import numpy as np
import pytest

from synthetic_lerobot import SYNTHETIC_EPISODE_LENGTHS, SYNTHETIC_FPS, synthetic_value


@pytest.fixture(scope="session")
def synthetic_lerobot_root(tmp_path_factory) -> Path:
    """Write a tiny native LeRobot v3 dataset with traceable state/action values.

    Episode ``e`` frame ``f`` stores ``observation.state = [100e + f, e]`` and
    ``action = state + 0.5`` so tests can check temporal alignment exactly.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path_factory.mktemp("lerobot") / "synthetic"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    dataset = LeRobotDataset.create(
        "test/synthetic",
        fps=SYNTHETIC_FPS,
        features=features,
        root=root,
        use_videos=False,
    )
    for episode_index, length in enumerate(SYNTHETIC_EPISODE_LENGTHS):
        for frame_index in range(length):
            state = np.array(
                [synthetic_value(episode_index, frame_index), episode_index], dtype=np.float32
            )
            dataset.add_frame(
                {"observation.state": state, "action": state + 0.5, "task": f"task {episode_index}"}
            )
        dataset.save_episode()
    dataset.finalize()
    return root


@pytest.fixture
def synthetic_data_config(synthetic_lerobot_root):
    def make(**sampling):
        return {
            "source": {
                "backend": "local",
                "dataset_id": "test/synthetic",
                "root": str(synthetic_lerobot_root),
            },
            "sampling": {"action_horizon": 3, **sampling},
        }

    return make
