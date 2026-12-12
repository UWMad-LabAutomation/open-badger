import json

import numpy as np
import pytest

from open_badger.sim import rollout
from open_badger.sim.gate import choose_gate_episodes, state_drift
from open_badger.sim.rollout import add_indicator, episode_seed

INSTRUCTION = "Open the left drawer."
PROMPT = f"<|im_start|>user\n<image-1>{INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n"


def test_shards_cover_every_scene_once():
    items = list(range(10))
    shards = [rollout.shard(items, i, 3) for i in range(3)]
    assert sorted(sum(shards, [])) == items and shards[0] == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        rollout.shard(items, 3, 3)


def test_finished_episodes_are_skipped(tmp_path):
    results = tmp_path / "results-0.jsonl"
    assert rollout.done_episodes(results) == set()
    results.write_text(json.dumps({"task": "A", "episode": 4}) + "\n\n")
    assert rollout.done_episodes(results) == {("A", 4)}


def test_videos_are_the_first_scenes_of_each_task():
    scenes = [{"task": t, "episode": e} for t in ("A", "B") for e in (5, 1, 9)]
    assert rollout.video_scenes(scenes, 2) == {("A", 5), ("A", 1), ("B", 5), ("B", 1)}


def test_policy_input_is_a_batch_of_one_like_the_official_client():
    obs = {"video.cam": np.zeros((4, 4, 3), np.uint8), "state.x": np.zeros(3), "annotation.human.task_description": INSTRUCTION}
    batch = rollout.policy_input(obs)
    assert batch["video.cam"].shape == (1, 1, 4, 4, 3) and batch["state.x"].shape == (1, 1, 3)
    assert batch["annotation.human.task_description"] == (INSTRUCTION,)
    assert np.array(batch["annotation.human.task_description"])[0] == INSTRUCTION


class FakeAdapter:
    def __init__(self, succeed_at=None):
        self.steps, self.succeed_at = 0, succeed_at

    def observe(self):
        return {"video.robot0_agentview_left": np.zeros((2, 2, 3)), "state.x": np.zeros(3),
                "annotation.human.task_description": INSTRUCTION}

    def step(self, action):
        assert all(np.asarray(v).shape == (1,) for v in action.values())
        self.steps += 1
        return self.observe(), self.succeed_at is not None and self.steps >= self.succeed_at


class FakePolicy:
    calls = 0

    def get_action(self, batch):
        self.calls += 1
        assert batch["state.x"].shape[:2] == (1, 1)
        return {"action.gripper_close": np.zeros((1, 16, 1))}


def test_episode_runs_chunks_until_the_horizon():
    adapter, policy = FakeAdapter(), FakePolicy()
    out = rollout.run_episode(adapter, policy, horizon=40, action_steps=16, stop_on_success=True)
    assert out["steps"] == 40 and not out["success"] and out["policy_calls"] == 3


def test_episode_stops_at_first_success_or_keeps_going():
    out = rollout.run_episode(FakeAdapter(succeed_at=20), FakePolicy(), 100, 16, stop_on_success=True)
    assert (out["success"], out["first_success_step"], out["steps"]) == (True, 20, 20)
    frames = []
    out = rollout.run_episode(FakeAdapter(succeed_at=20), FakePolicy(), 50, 16, stop_on_success=False, frames=frames)
    assert (out["first_success_step"], out["steps"], len(frames)) == (20, 50, 50)


def test_indicator_goes_after_the_instruction_as_in_training():
    assert add_indicator([PROMPT], INSTRUCTION, None) == [PROMPT]
    assert add_indicator([PROMPT], INSTRUCTION, "positive") == [PROMPT.replace(INSTRUCTION, INSTRUCTION + "\nAdvantage: positive")]


def test_episode_seed_is_stable_and_per_scene():
    assert episode_seed("A", 3) == episode_seed("A", 3)
    assert len({episode_seed("A", 3), episode_seed("A", 4), episode_seed("B", 3)}) == 3


def test_gate_replays_humans_then_a_rollout_success_and_failures():
    recs = {0: {"source": "human"}, 1: {"source": "rollout", "is_success": False}, 2: {"source": "human"},
            3: {"source": "rollout", "is_success": True}, 4: {"source": "rollout", "is_success": False}, 5: {"source": "human"}}
    assert choose_gate_episodes(recs, humans=2, rollouts=2) == [0, 2, 3, 1]


def test_state_drift_reports_first_divergence():
    recorded = np.zeros((5, 3))
    replayed = np.zeros((5, 3))
    replayed[:, 0] = 0.05
    replayed[3:, 1:] = 0.1
    drift = state_drift(replayed, recorded)
    assert drift["first_step_above_1e-3"] == 3 and drift["max"] == pytest.approx(np.sqrt(0.02))
