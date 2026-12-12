"""Closed-loop rollouts of one policy on the manifest's recorded scenes.

Each episode rebuilds a recorded scene, then asks the policy for a 16-step action chunk, executes it open loop and repeats
until the task's horizon (or the first success with ``stop_on_success``). Success is RoboCasa's ``_check_success`` at any
step. One JSON line per episode goes to ``results-<shard>.jsonl``; episodes already there are skipped, so a restarted job
continues where it stopped.

    badger sim eval --config configs/evaluation/sim.yaml --policy sl --checkpoint <dir> [--shard 0 --shards 4]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from open_badger.sim import scenes as S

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
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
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

    from open_badger.sim.env import PolicyAdapter, load_scene, make_env
    from open_badger.sim.policy import episode_seed, load_policy, seed_everything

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
