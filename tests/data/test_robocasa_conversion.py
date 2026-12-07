import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import convert_robocasa as convert


def write_episode(task_root, index, success_flags, nested=False):
    path = task_root / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    column = [[flag] for flag in success_flags] if nested else list(success_flags)
    pq.write_table(pa.table({"next.success": column}), path)


def write_task(tmp_path, name, episodes):
    root = tmp_path / name
    (root / "meta").mkdir(parents=True)
    lines = []
    for index, (success, flags, length) in enumerate(episodes):
        write_episode(root, index, flags, nested=index % 2 == 0)
        lines.append(json.dumps({
            "episode_index": index, "is_success": success, "length": length, "source": "rollout",
            "policy": "p", "layout_id": 1, "style_id": 2,
        }))
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines))
    return root


def test_first_success_frame_handles_scalar_and_nested_flags(tmp_path):
    write_episode(tmp_path, 0, [False, False, True, True])
    write_episode(tmp_path, 1, [False, False, True, True], nested=True)
    write_episode(tmp_path, 2, [False, False, False])

    paths = [tmp_path / "data" / "chunk-000" / f"episode_{i:06d}.parquet" for i in range(3)]

    assert [convert.first_success_frame(p) for p in paths] == [2, 2, None]


def test_outcomes_record_success_first_success_frame_and_episode_metadata(tmp_path):
    root = write_task(tmp_path, "TaskA", [
        (True, [False, True, True], 3),
        (False, [False, False, False, False], 4),
    ])

    outcomes = convert.build_episode_outcomes(root)

    assert outcomes[0] == {"success": True, "first_success_frame": 1, "source": "rollout",
                           "policy": "p", "layout_id": 1, "style_id": 2, "length": 3}
    assert outcomes[1]["success"] is False and outcomes[1]["first_success_frame"] is None


def test_outcomes_reject_a_success_flag_that_disagrees_with_the_frames(tmp_path):
    root = write_task(tmp_path, "TaskA", [(True, [False, False], 2)])

    with pytest.raises(ValueError, match="disagrees"):
        convert.build_episode_outcomes(root)


def test_merged_outcomes_offset_episode_indices_in_task_order():
    first = {0: {"success": True}, 1: {"success": False}}
    second = {0: {"success": False}, 1: {"success": True}, 2: {"success": True}}

    merged = convert.merge_outcomes([("A", first), ("B", second)])

    assert sorted(merged) == [0, 1, 2, 3, 4]
    assert (merged[2]["task"], merged[2]["source_episode_index"]) == ("B", 0)
    assert merged[4]["success"] is True and merged[1]["task"] == "A"
    with pytest.raises(ValueError, match="indices"):
        convert.merge_outcomes([("C", {0: {}, 2: {}})])


def test_written_outcomes_load_with_the_critic_loader(tmp_path):
    from open_badger.data.returns import load_episode_outcomes

    path = convert.write_outcomes(tmp_path, {0: {"success": True}, 1: {"success": False}})

    assert load_episode_outcomes(path) == {0: True, 1: False}
