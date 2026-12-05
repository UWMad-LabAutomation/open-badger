"""Constants describing the synthetic LeRobot dataset built in ``conftest.py``."""

SYNTHETIC_FPS = 10
SYNTHETIC_EPISODE_LENGTHS = (5, 7, 4)


def synthetic_value(episode_index: int, frame_index: int) -> float:
    """Encode the source episode and frame in every synthetic state value."""
    return float(episode_index * 100 + frame_index)
