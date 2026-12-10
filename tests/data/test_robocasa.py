import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from open_badger.data import robocasa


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

    assert [robocasa.first_success_frame(p) for p in paths] == [2, 2, None]


def test_outcomes_record_success_first_success_frame_and_episode_metadata(tmp_path):
    root = write_task(tmp_path, "TaskA", [
        (True, [False, True, True], 3),
        (False, [False, False, False, False], 4),
    ])

    outcomes = robocasa.build_episode_outcomes(root)

    assert outcomes[0] == {"success": True, "first_success_frame": 1, "source": "rollout",
                           "policy": "p", "layout_id": 1, "style_id": 2, "length": 3,
                           "split": None, "original_episode_index": None}
    assert outcomes[1]["success"] is False and outcomes[1]["first_success_frame"] is None


def test_outcomes_reject_a_success_flag_that_disagrees_with_the_frames(tmp_path):
    root = write_task(tmp_path, "TaskA", [(True, [False, False], 2)])

    with pytest.raises(ValueError, match="disagrees"):
        robocasa.build_episode_outcomes(root)


def test_merged_outcomes_offset_episode_indices_in_task_order():
    first = {0: {"success": True}, 1: {"success": False}}
    second = {0: {"success": False}, 1: {"success": True}, 2: {"success": True}}

    merged = robocasa.merge_outcomes([("A", first), ("B", second)])

    assert sorted(merged) == [0, 1, 2, 3, 4]
    assert (merged[2]["task"], merged[2]["source_episode_index"]) == ("B", 0)
    assert merged[4]["success"] is True and merged[1]["task"] == "A"
    with pytest.raises(ValueError, match="indices"):
        robocasa.merge_outcomes([("C", {0: {}, 2: {}})])


def test_written_outcomes_load_with_the_critic_loader(tmp_path):
    from open_badger.data.returns import load_episode_outcomes

    path = robocasa.write_outcomes(tmp_path, {0: {"success": True}, 1: {"success": False}})

    assert load_episode_outcomes(path) == {0: True, 1: False}


def write_gapped_task(tmp_path, kept=(0, 1, 3), lengths=(2, 3, 4)):
    root = tmp_path / "gapped"
    (root / "meta").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "chunks_size": 1000, "features": {
        "cam": {"dtype": "video"}, "next.success": {"dtype": "bool"}}}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "tasks.jsonl").write_text("{}")
    episodes, stats, start = [], [], 0
    for old, length in zip(kept, lengths):
        table = pa.table({
            "episode_index": pa.array([old] * length, pa.int64()),
            "index": pa.array(range(100 * old, 100 * old + length), pa.int64()),
            "frame_index": pa.array(range(length), pa.int64()),
            "next.success": [i == length - 1 for i in range(length)],
        })
        path = root / "data" / "chunk-000" / f"episode_{old:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        video = root / "videos" / "chunk-000" / "cam" / f"episode_{old:06d}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(f"video{old}".encode())
        episodes.append(json.dumps({"episode_index": old, "is_success": True, "length": length}))
        stats.append(json.dumps({"episode_index": old, "stats": {"episode_index": {}, "index": {}, "x": {"min": [1]}}}))
    (root / "meta" / "episodes.jsonl").write_text("\n".join(episodes))
    (root / "meta" / "episodes_stats.jsonl").write_text("\n".join(stats))
    return root


def test_gapped_episode_numbers_are_detected(tmp_path):
    assert not robocasa.is_contiguous(write_gapped_task(tmp_path))
    assert robocasa.is_contiguous(write_task(tmp_path, "Clean", [(True, [True], 1)]))


def test_contiguous_copy_renumbers_episodes_frame_index_files_and_stats(tmp_path):
    src = write_gapped_task(tmp_path)

    dst = robocasa.make_contiguous_copy(src, tmp_path / "fixed")

    assert robocasa.is_contiguous(dst)
    episodes = robocasa.read_episodes(dst)
    assert [e["original_episode_index"] for e in episodes] == [0, 1, 3]
    tables = [pq.read_table(dst / "data" / "chunk-000" / f"episode_{i:06d}.parquet").to_pydict()
              for i in range(3)]
    assert [set(t["episode_index"]) for t in tables] == [{0}, {1}, {2}]
    assert [t["index"] for t in tables] == [[0, 1], [2, 3, 4], [5, 6, 7, 8]]
    assert [(dst / "videos" / "chunk-000" / "cam" / f"episode_{i:06d}.mp4").read_bytes()
            for i in range(3)] == [b"video0", b"video1", b"video3"]
    stats = [json.loads(line) for line in (dst / "meta" / "episodes_stats.jsonl").read_text().splitlines()]
    assert [r["episode_index"] for r in stats] == [0, 1, 2]
    assert stats[2]["stats"]["index"]["min"] == [5] and stats[2]["stats"]["index"]["max"] == [8]
    assert stats[1]["stats"]["episode_index"]["max"] == [1] and stats[1]["stats"]["x"] == {"min": [1]}
    assert (src / "data" / "chunk-000" / "episode_000003.parquet").is_file()
    assert (dst / "meta" / "tasks.jsonl").is_file() and not (tmp_path / "fixed.partial").exists()


def test_already_converted_task_gets_its_outcomes_rebuilt_from_the_v21_original(tmp_path):
    task = tmp_path / "Task"
    converted = task / "lerobot"
    (converted / "meta").mkdir(parents=True)
    (converted / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    robocasa.write_outcomes(converted, {0: {"success": False}})
    write_task(task, "lerobot_old", [(True, [False, True], 2)])

    outcomes, root = robocasa.convert_task("Task", converted)

    assert root == converted and outcomes[0]["first_success_frame"] == 1 and "split" in outcomes[0]
    written = json.loads((converted / "meta" / "episode_outcomes.json").read_text())["episodes"]
    assert written["0"]["success"] is True and written["0"]["first_success_frame"] == 1


def test_each_episode_gets_its_own_linked_video_with_zero_offsets(tmp_path):
    root = tmp_path / "merged"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "cam" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "cam" / "chunk-000" / "file-000.mp4").write_bytes(b"merged")
    (root / "meta" / "info.json").write_text(json.dumps({
        "fps": 10, "chunks_size": 2, "features": {"cam": {"dtype": "video"}, "x": {"dtype": "float32"}},
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))
    columns = {"episode_index": [0, 1, 2]}
    for name, values in (("chunk_index", [0, 0, 0]), ("file_index", [0, 0, 0]),
                         ("from_timestamp", [0.0, 3.1, 7.2]), ("to_timestamp", [3.1, 7.2, 9.0])):
        columns[f"videos/cam/{name}"] = values
    pq.write_table(pa.table(columns), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    outcomes = {i: {"task": "T", "source_episode_index": i, "length": n} for i, n in enumerate((30, 40, 20))}
    source = tmp_path / "src"
    for i in range(3):
        video = robocasa.source_video(source, "cam", i)
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(f"v{i}".encode())

    robocasa.split_videos(root, outcomes, {"T": source})

    paths = [root / "videos" / "cam" / f"chunk-{i // 2:03d}" / f"file-{i % 2:03d}.mp4" for i in range(3)]
    assert [p.read_bytes() for p in paths] == [b"v0", b"v1", b"v2"]
    assert not (root / "videos" / "cam" / "chunk-000" / "file-000.mp4").read_bytes() == b"merged"
    table = pq.read_table(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pydict()
    assert table["videos/cam/chunk_index"] == [0, 0, 1] and table["videos/cam/file_index"] == [0, 1, 0]
    assert table["videos/cam/from_timestamp"] == [0.0, 0.0, 0.0]
    assert table["videos/cam/to_timestamp"] == [3.0, 4.0, 2.0]
