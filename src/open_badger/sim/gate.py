"""Replay gate: does this simulator reproduce the recorded episodes?

For a few recorded episodes per task (human demonstrations and rollouts) it rebuilds the scene, checks the first state,
replays the recorded actions open loop and measures how far the simulator state drifts from ``states.npz``, compares the
rendered camera frames with the recorded videos, and compares the success check with the recorded outcome. It also records
the OpenGL backend and simulation speed. Nothing here involves a policy.

    badger sim gate --config configs/evaluation/sim.yaml [--output-dir outputs/sim/gate]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from open_badger.config import read_config
from open_badger.sim import scenes as S


def choose_gate_episodes(records: Mapping[int, Mapping[str, Any]], humans: int, rollouts: int) -> list[int]:
    """The first ``humans`` human demonstrations and ``rollouts`` rollouts (one success, then failures) by episode index."""
    ordered = sorted(records)
    human = [e for e in ordered if records[e].get("source") == "human"][:humans]
    rollout_success = [e for e in ordered if records[e].get("source") != "human" and records[e].get("is_success")]
    rollout_failure = [e for e in ordered if records[e].get("source") != "human" and not records[e].get("is_success")]
    rollout = (rollout_success[:1] + rollout_failure)[:rollouts]
    return human + rollout


def state_drift(replayed: np.ndarray, recorded: np.ndarray) -> dict[str, Any]:
    """Per-step L2 distance between replayed and recorded states (both ``[T, D]``), without the time entry (column 0):
    the recordings' clock advances 0.1 s on their first step and 0.05 s after, so it is offset by one step from any replay."""
    steps = min(len(replayed), len(recorded))
    error = np.linalg.norm(replayed[:steps, 1:] - recorded[:steps, 1:], axis=1)
    exceeded = np.flatnonzero(error > 1e-3)
    return {
        "steps": int(steps), "max": float(error.max(initial=0.0)), "final": float(error[-1]) if steps else 0.0,
        "first_step_above_1e-3": int(exceeded[0]) if exceeded.size else None,
        "at": {str(t): float(error[t]) for t in (1, 10, 50, 100, 200) if t < steps},
    }


def video_frame(dataset: Path, episode: int, camera: str, frame: int) -> np.ndarray | None:
    """One RGB frame of a recorded camera video."""
    import av

    files = sorted(Path(dataset).glob(f"videos/*/observation.images.{camera}/episode_{episode:06d}.mp4"))
    if not files:
        return None
    with av.open(str(files[0])) as container:
        for index, decoded in enumerate(container.decode(video=0)):
            if index == frame:
                return decoded.to_ndarray(format="rgb24")
    return None


def frame_difference(rendered: np.ndarray, recorded: np.ndarray) -> dict[str, float]:
    a, b = rendered.astype(np.float64), recorded.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    return {"mean_abs": float(np.mean(np.abs(a - b))), "psnr": float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))}


def replay_episode(env: Any, adapter: Any, dataset: Path, episode: int, frames: Sequence[int], image_dir: Path) -> dict[str, Any]:
    from open_badger.sim.rollout import CAMERAS, flat_state, load_scene

    states = S.read_states(dataset, episode)
    actions = S.read_env_actions(dataset, episode)
    table = S.read_episode_table(dataset, episode)
    recorded_success = [bool(x) for x in table.column("next.success").to_pylist()]

    started = time.perf_counter()
    load_scene(env, S.read_model_xml(dataset, episode), S.read_ep_meta(dataset, episode), states[0])
    load_seconds = time.perf_counter() - started
    initial_error = float(np.linalg.norm(flat_state(env) - states[0]))

    result: dict[str, Any] = {"episode": episode, "length": len(actions), "states": len(states), "load_seconds": load_seconds,
                              "initial_state_error": initial_error, "frames": {}}
    images = {0: adapter.observe()}
    replayed = [flat_state(env)]
    success_steps = []
    started = time.perf_counter()
    for t, action in enumerate(actions):
        env.step(action)
        replayed.append(flat_state(env))
        if env._check_success():
            success_steps.append(t)
        if t + 1 in frames:
            images[t + 1] = adapter.observe()
    seconds = time.perf_counter() - started
    result["steps_per_second"] = len(actions) / seconds if seconds else None
    # states[t] is the state before action t, so the replay after action t is compared with states[t + 1].
    result["drift"] = state_drift(np.stack(replayed[1:-1]), states[1:]) if len(states) > 1 else None
    result["success"] = {
        "recorded_any": any(recorded_success), "replayed_any": bool(success_steps),
        "recorded_first": recorded_success.index(True) if any(recorded_success) else None,
        "replayed_first": success_steps[0] if success_steps else None,
    }

    image_dir.mkdir(parents=True, exist_ok=True)
    for frame, obs in images.items():
        for camera in CAMERAS:
            rendered = np.asarray(obs[f"video.{camera}"])
            recorded = video_frame(dataset, episode, camera, frame)
            entry: dict[str, Any] = {"recorded_found": recorded is not None}
            if recorded is not None and recorded.shape == rendered.shape:
                entry.update(frame_difference(rendered, recorded))
                _save_pair(image_dir / f"ep{episode:06d}_t{frame:04d}_{camera}.png", rendered, recorded)
            elif recorded is not None:
                entry["shape_mismatch"] = [list(rendered.shape), list(recorded.shape)]
            result["frames"][f"{frame}/{camera}"] = entry
    return result


def _save_pair(path: Path, rendered: np.ndarray, recorded: np.ndarray) -> None:
    import imageio.v2 as imageio

    diff = np.clip(np.abs(rendered.astype(np.int16) - recorded.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    imageio.imwrite(path, np.concatenate([rendered, recorded, diff], axis=1))


def gl_info() -> dict[str, Any]:
    info = {"MUJOCO_GL": os.environ.get("MUJOCO_GL"), "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM")}
    try:
        import mujoco
        import robocasa
        import robosuite

        info.update(mujoco=mujoco.__version__, robosuite=robosuite.__version__, robocasa=getattr(robocasa, "__version__", None))
    except Exception as error:  # noqa: BLE001 - reported, not fatal
        info["import_error"] = repr(error)
    return info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="badger sim gate", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/sim.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <output_dir>/gate of the config.")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--episodes", type=int, nargs="+", default=None, help="Replay these episodes instead of the default choice.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = read_config(args.config)
    output = args.output_dir or Path(config["output_dir"]) / "gate"
    output.mkdir(parents=True, exist_ok=True)
    camera, gate = config["camera"], config["gate"]
    report: dict[str, Any] = {"gl": gl_info(), "tasks": {}}
    print(json.dumps(report["gl"]), flush=True)

    from open_badger.sim.rollout import PolicyAdapter, make_env

    for task, spec in config["tasks"].items():
        if args.tasks and task not in args.tasks:
            continue
        dataset = Path(spec["dataset"])
        records = S.read_episode_records(dataset)
        episodes = args.episodes or choose_gate_episodes(records, gate["human_episodes_per_task"], gate["rollout_episodes_per_task"])
        env = make_env(S.env_kwargs(dataset), camera["width"], camera["height"])
        adapter = PolicyAdapter(env, camera["width"], camera["height"])
        results = []
        for episode in episodes:
            try:
                result = replay_episode(env, adapter, dataset, episode, gate["frames_to_compare"], output / "frames" / task)
                result.update(source=records[episode].get("source"), recorded_success=records[episode].get("is_success"))
            except Exception as error:  # noqa: BLE001 - one broken episode should not hide the others
                result = {"episode": episode, "error": repr(error)}
            print(f"{task} episode {episode}: {json.dumps(result, default=str)}", flush=True)
            results.append(result)
        env.close()
        report["tasks"][task] = results
    (output / "gate.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"-> {output / 'gate.json'}")
    errors = [r for rs in report["tasks"].values() for r in rs if "error" in r]
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
