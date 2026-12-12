import json

import numpy as np
import pytest

from open_badger.sim import scenes as S


def records(task, episodes, human=()):
    return {e: {"episode_index": e, "source": "human" if e in human else "rollout", "policy": "p", "is_success": e % 2 == 0,
                "layout_id": e % 5, "style_id": e % 7, "length": 100 + e} for e in episodes}


SUBSET = {"episodes": [{"task": "A", "source_episode": e} for e in (3, 1, 2)] + [{"task": "B", "source_episode": 0}]}


def test_scenes_are_the_subset_then_heldout_episodes_outside_it():
    recs = {"A": records("A", range(20)), "B": records("B", range(10))}

    scenes = S.select_scenes(SUBSET, recs, heldout_per_task=4, seed=0)

    a = [s for s in scenes if s["task"] == "A"]
    assert [s["episode"] for s in a if s["split"] == "train"] == [1, 2, 3]
    heldout = [s["episode"] for s in a if s["split"] == "heldout"]
    assert len(heldout) == 4 and heldout == sorted(heldout) and not set(heldout) & {1, 2, 3}
    assert [s["episode"] for s in scenes if s["task"] == "B" and s["split"] == "train"] == [0]
    assert scenes == S.select_scenes(SUBSET, recs, heldout_per_task=4, seed=0)
    assert scenes != S.select_scenes(SUBSET, recs, heldout_per_task=4, seed=1)


def test_scene_selection_refuses_missing_or_too_few_episodes():
    with pytest.raises(ValueError, match="missing"):
        S.select_scenes(SUBSET, {"A": records("A", range(2)), "B": records("B", range(5))}, 1, 0)
    with pytest.raises(ValueError, match="only"):
        S.select_scenes(SUBSET, {"A": records("A", range(5)), "B": records("B", range(5))}, 3, 0)


def test_summary_counts_split_source_and_outcome():
    recs = {"A": records("A", range(20), human={1}), "B": records("B", range(10))}
    summary = S.summarize(S.select_scenes(SUBSET, recs, 4, 0))

    assert summary["A"]["train/human/failure"] == 1
    assert sum(summary["A"].values()) == 7 and sum(summary["B"].values()) == 5


def test_dataset_actions_are_reordered_to_the_environment_order():
    modality = {"action": {"base_motion": {"start": 0, "end": 4}, "control_mode": {"start": 4, "end": 5},
                           "end_effector_position": {"start": 5, "end": 8}, "end_effector_rotation": {"start": 8, "end": 11},
                           "gripper_close": {"start": 11, "end": 12}}}
    dataset_action = np.array([[10, 11, 12, 13, 20, 30, 31, 32, 40, 41, 42, 50]], dtype=float)

    env_action = S.to_env_actions(dataset_action, modality)

    assert env_action.tolist() == [[30, 31, 32, 40, 41, 42, 50, 10, 11, 12, 13, 20]]


def test_episode_files_and_records_are_read(tmp_path):
    episode = S.episode_dir(tmp_path, 7)
    episode.mkdir(parents=True)
    np.savez(episode / "states.npz", states=np.arange(6.0).reshape(3, 2))
    import gzip

    with gzip.open(episode / "model.xml.gz", "wb") as handle:
        handle.write(b"<mujoco/>")
    (episode / "ep_meta.json").write_text(json.dumps({"lang": "Open the drawer."}))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 7, "source": "human"}) + "\n")
    (tmp_path / "extras/dataset_meta.json").write_text(json.dumps({"env_args": {"env_name": "OpenDrawer", "env_kwargs": {"robots": "PandaOmron"}}}))

    assert S.read_states(tmp_path, 7).shape == (3, 2)
    assert S.read_model_xml(tmp_path, 7) == "<mujoco/>"
    assert S.read_ep_meta(tmp_path, 7)["lang"] == "Open the drawer."
    assert S.read_episode_records(tmp_path)[7]["source"] == "human"
    assert S.env_kwargs(tmp_path) == {"robots": "PandaOmron", "env_name": "OpenDrawer"}
