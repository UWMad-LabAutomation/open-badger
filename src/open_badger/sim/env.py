"""RoboCasa environments rebuilt from recorded episodes (simulation image only).

The environment is made with the dataset's recorded arguments (robot, controller configs) plus offscreen cameras. A scene is
loaded the way RoboCasa's ``playback_dataset.py`` does it: episode metadata, then the recorded MuJoCo model with its asset
paths remapped to this install, then the first recorded state. Observations and actions go through RoboCasa's own gym
wrapper mapping, so the policy sees exactly what the official evaluation gives it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


def make_env(recorded_kwargs: Mapping[str, Any], width: int, height: int, cameras: Sequence[str] = CAMERAS) -> Any:
    """A robosuite environment with the recorded arguments and offscreen camera observations."""
    import robocasa  # noqa: F401 - registers the kitchen environments
    import robosuite

    kwargs = dict(recorded_kwargs)
    kwargs.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, camera_depths=False, ignore_done=True,
        camera_names=list(cameras), camera_widths=width, camera_heights=height, renderer="mjviewer",
    )
    return robosuite.make(**kwargs)


def load_scene(env: Any, model_xml: str, ep_meta: Mapping[str, Any], state: np.ndarray) -> None:
    """Rebuild a recorded scene and set its first state (RoboCasa's ``reset_to``)."""
    env.set_ep_meta(dict(ep_meta))
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(model_xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(np.asarray(state))
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()


def flat_state(env: Any) -> np.ndarray:
    return np.array(env.sim.get_state().flatten())


class PolicyAdapter:
    """RoboCasa's gym-wrapper observation and action mapping around an already built environment."""

    def __init__(self, env: Any, width: int, height: int, cameras: Sequence[str] = CAMERAS) -> None:
        from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter, RoboCasaGymEnv

        wrapper = RoboCasaGymEnv.__new__(RoboCasaGymEnv)
        wrapper.__dict__.update(
            env=env, env_name=env.__class__.__name__, key_converter=PandaOmronKeyConverter, camera_names=list(cameras),
            camera_widths=width, camera_heights=height, enable_render=True, render_obs_key=f"{cameras[0]}_image",
            render_cache=None,
        )
        self.wrapper = wrapper
        self.env = env

    def observe(self) -> dict[str, Any]:
        """The current observation in the policy's keys (``video.*``, ``state.*``, the instruction)."""
        raw = self.env._get_observations(force_update=True)
        return self.wrapper.get_observation(raw)

    def step(self, action: Mapping[str, np.ndarray]) -> tuple[dict[str, Any], bool]:
        """One environment step from one action of a chunk; returns the observation and the official success check."""
        obs, _, _, _, info = self.wrapper.step({k: np.asarray(v) for k, v in action.items()})
        return obs, bool(info["success"])

    def success(self) -> bool:
        return bool(self.env._check_success())


def instruction(ep_meta: Mapping[str, Any] | str) -> str:
    meta = json.loads(ep_meta) if isinstance(ep_meta, str) else ep_meta
    return str(meta.get("lang", ""))
