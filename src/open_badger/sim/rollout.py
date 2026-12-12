"""Closed-loop rollouts of one policy on the manifest's recorded scenes (simulation image).

Each episode rebuilds a recorded scene, then asks the policy for a 16-step action chunk, executes it open loop and repeats
until the task's horizon (or the first success with ``stop_on_success``). Success is RoboCasa's ``_check_success`` at any
step. One JSON line per episode goes to ``results-<shard>.jsonl``; episodes already there are skipped, so a restarted job
continues where it stopped.

The environment is made with the dataset's recorded arguments (robot, controller configs) plus offscreen cameras. A scene is
loaded the way RoboCasa's ``playback_dataset.py`` does it: episode metadata, then the recorded MuJoCo model with its asset
paths remapped to this install, then the first recorded state. Observations and actions go through RoboCasa's own gym
wrapper mapping, so the policy sees exactly what the official evaluation gives it.

Every policy is the official ``Gr00tPolicy`` with the ``panda_omron`` data config, the checkpoint's own normalization
statistics (``experiment_cfg/metadata.json``) and 4 denoising steps. For RECAP and RECAP+ the advantage indicator is put into
the rendered prompt exactly where training put it (``open_badger.groot.data.append_indicator``).

    badger sim eval --config configs/evaluation/sim.yaml --policy sl --checkpoint <dir> [--shard 0 --shards 4]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from open_badger.config import read_config
from open_badger.sim import scenes as S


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


INDICATORS = {"positive": 1, "negative": 0}


def episode_seed(task: str, episode: int, base: int = 0) -> int:
    """One seed per scene, the same for every policy, so the policies' sampling noise is paired too."""
    digest = hashlib.sha256(f"{base}/{task}/{episode}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def add_indicator(text_list: list[str], instruction: str, indicator: str | None) -> list[str]:
    """The rendered prompts with the advantage indicator after the instruction (unchanged without an indicator)."""
    if indicator is None:
        return list(text_list)
    from open_badger.groot.data import append_indicator

    return [append_indicator(prompt, instruction, INDICATORS[indicator]) for prompt in text_list]


def install_indicator(policy: Any, indicator: str | None) -> None:
    """Make the policy's GR00T transform render every prompt with ``indicator``."""
    if indicator is None:
        return
    if indicator not in INDICATORS:
        raise ValueError(f"Unknown indicator {indicator!r}; expected one of {sorted(INDICATORS)}.")
    from gr00t.model.transforms import GR00TTransform

    transforms = [t for t in policy._modality_transform.transforms if isinstance(t, GR00TTransform)]
    if len(transforms) != 1:
        raise RuntimeError(f"Expected one GR00TTransform in the policy's transforms, found {len(transforms)}.")
    transform = transforms[0]
    original = transform._apply_vlm_processing

    def with_indicator(batch: dict) -> Any:
        language = batch["language"][0] if isinstance(batch["language"], list) else batch["language"]
        out = original(batch)
        content = out["eagle_content"]
        content["text_list"] = add_indicator(content["text_list"], str(language), indicator)
        return out

    object.__setattr__(transform, "_apply_vlm_processing", with_indicator)


def load_policy(checkpoint: Path, settings: Mapping[str, Any], indicator: str | None, device: str = "cuda") -> Any:
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy

    data_config = DATA_CONFIG_MAP[settings["data_config"]]
    policy = Gr00tPolicy(
        model_path=str(checkpoint), embodiment_tag=settings["embodiment_tag"], modality_config=data_config.modality_config(),
        modality_transform=data_config.transform(), denoising_steps=int(settings["denoising_steps"]), device=device,
    )
    install_indicator(policy, indicator)
    return policy


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


POLICY_KEYS = ("video.", "state.")


def shard(items: Sequence[Any], index: int, count: int) -> list[Any]:
    """Every ``count``-th item starting at ``index``, so each worker gets a share of every task."""
    if not 0 <= index < count:
        raise ValueError(f"Shard {index} of {count}.")
    return list(items[index::count])


def done_episodes(results: Path) -> set[tuple[str, int]]:
    if not results.exists():
        return set()
    done = set()
    for line in results.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done.add((row["task"], int(row["episode"])))
    return done


def video_scenes(scenes: Sequence[Mapping[str, Any]], per_task: int) -> set[tuple[str, int]]:
    """The first ``per_task`` scenes of each task in manifest order."""
    chosen: dict[str, list[int]] = {}
    for scene in scenes:
        chosen.setdefault(scene["task"], [])
        if len(chosen[scene["task"]]) < per_task:
            chosen[scene["task"]].append(int(scene["episode"]))
    return {(task, e) for task, episodes in chosen.items() for e in episodes}


def policy_input(obs: Mapping[str, Any]) -> dict[str, Any]:
    """One observation as a batch of one, the way the official vectorized client sends it: video and state ``[1, 1, ...]``
    (batch, time) and the instruction as a 1-tuple of strings."""
    batch: dict[str, Any] = {k: np.asarray(v)[None, None] for k, v in obs.items() if k.startswith(POLICY_KEYS)}
    batch["annotation.human.task_description"] = (str(obs["annotation.human.task_description"]),)
    return batch


def run_episode(adapter: Any, policy: Any, horizon: int, action_steps: int, stop_on_success: bool, frames: list | None = None) -> dict[str, Any]:
    obs = adapter.observe()
    steps, first_success, calls, policy_seconds = 0, None, 0, 0.0
    while steps < horizon:
        started = time.perf_counter()
        chunk = {k: np.asarray(v)[0] for k, v in policy.get_action(policy_input(obs)).items()}
        policy_seconds += time.perf_counter() - started
        calls += 1
        length = min(action_steps, *(len(v) for v in chunk.values()))
        for i in range(length):
            obs, success = adapter.step({k: v[i] for k, v in chunk.items()})
            steps += 1
            if frames is not None:
                frames.append(np.asarray(obs["video.robot0_agentview_left"]))
            if success and first_success is None:
                first_success = steps
            if steps >= horizon or (stop_on_success and first_success is not None):
                break
        if stop_on_success and first_success is not None:
            break
    return {"success": first_success is not None, "first_success_step": first_success, "steps": steps,
            "policy_calls": calls, "policy_seconds": round(policy_seconds, 3)}


def write_video(path: Path, frames: Sequence[np.ndarray], fps: int = 20) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame, dtype=np.uint8), format="rgb24")))
        container.mux(stream.encode())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="badger sim eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/sim.yaml"))
    parser.add_argument("--policy", required=True, help="A name under policies: in the config.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local checkpoint directory.")
    parser.add_argument("--manifest", type=Path, default=None, help="Default: scenes.manifest of the config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <output_dir>/<policy>.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Run at most this many episodes (smoke tests).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = read_config(args.config)
    spec = config["policies"][args.policy]
    output = args.output_dir or Path(config["output_dir"]) / args.policy
    output.mkdir(parents=True, exist_ok=True)
    results = output / f"results-{args.shard}.jsonl"
    scenes = S.load_manifest(args.manifest or Path(config["scenes"]["manifest"]))
    done = done_episodes(results)
    mine = [s for s in shard(scenes, args.shard, args.shards) if (s["task"], int(s["episode"])) not in done]
    if args.limit is not None:
        mine = mine[: args.limit]
    recorded = video_scenes(scenes, int(config["rollout"]["videos_per_task"]))
    print(f"{args.policy} shard {args.shard}/{args.shards}: {len(mine)} episodes to run -> {results}", flush=True)
    if not mine:
        return 0

    policy = load_policy(args.checkpoint, config["policy"], spec.get("indicator"))
    camera, rollout = config["camera"], config["rollout"]
    envs: dict[str, tuple[Any, Any]] = {}
    for scene in mine:
        task, episode = scene["task"], int(scene["episode"])
        dataset = Path(config["tasks"][task]["dataset"])
        if task not in envs:
            env = make_env(S.env_kwargs(dataset), camera["width"], camera["height"])
            envs[task] = (env, PolicyAdapter(env, camera["width"], camera["height"]))
        env, adapter = envs[task]
        seed = episode_seed(task, episode)
        started = time.perf_counter()
        load_scene(env, S.read_model_xml(dataset, episode), S.read_ep_meta(dataset, episode), S.read_states(dataset, episode)[0])
        seed_everything(seed)
        frames: list | None = [] if (task, episode) in recorded else None
        outcome = run_episode(adapter, policy, int(config["tasks"][task]["horizon"]), int(config["policy"]["action_steps"]),
                              bool(rollout["stop_on_success"]), frames)
        if frames:
            write_video(output / "videos" / task / f"episode_{episode:06d}.mp4", frames)
        row = {"policy": args.policy, **{k: scene[k] for k in ("task", "episode", "split", "source", "recorded_success")},
               "seed": seed, **outcome, "seconds": round(time.perf_counter() - started, 2)}
        with results.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    for env, _ in envs.values():
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
