import io
import threading

import yaml

from open_badger.launch import groot_job
from open_badger.launch.sagemaker import (
    GROOT_ENTRYPOINT_SCRIPT,
    build_groot_job_request,
    groot_input_files,
    job_s3_uris,
)

JOB = "open-badger-20261211-090000"

CONFIG = {
    "model": {"path": None, "repo": "r", "revision": "x", "subfolder": "s"},
    "data": {
        "datasets": {"PickPlaceCounterToCabinet": "datasets/a", "OpenDrawer": "datasets/b"},
        "subset": "outputs/groot/subset.json",
        "labels": "outputs/advantage_labels/advantage_labels.parquet",
    },
}


def launch_config(**overrides):
    config = {
        "region": "us-east-1",
        "role_arn": "arn:aws:iam::123456789012:role/Role",
        "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/open-badger:groot",
        "instance_type": "ml.g6e.12xlarge",
        "volume_size_gb": 500,
        "max_runtime_seconds": 21600,
        "s3": {"bucket": "b", "prefix": "ob", "dataset_uri": "s3://b/ob/groot/datasets"},
        "training": {"config": "configs/training/vla/groot.yaml", "args": []},
        "wandb": {"enabled": True},
    }
    config.update(overrides)
    return config


def test_resolved_config_points_at_the_job_inputs(tmp_path):
    resolved = groot_job.resolve_config(CONFIG, tmp_path / "ds", tmp_path / "in", tmp_path / "ckpt")

    assert resolved["data"]["datasets"] == {
        "PickPlaceCounterToCabinet": str(tmp_path / "ds/PickPlaceCounterToCabinet"),
        "OpenDrawer": str(tmp_path / "ds/OpenDrawer"),
    }
    assert resolved["data"]["subset"] == str(tmp_path / "in/subset.json")
    assert resolved["data"]["labels"] == str(tmp_path / "in/advantage_labels.parquet")
    assert resolved["model"]["path"] == str(tmp_path / "ckpt")
    assert CONFIG["data"]["subset"] == "outputs/groot/subset.json" and CONFIG["model"]["path"] is None


def test_missing_inputs_are_listed(tmp_path):
    (tmp_path / "ds/OpenDrawer").mkdir(parents=True)
    (tmp_path / "in").mkdir()
    (tmp_path / "in/subset.json").write_text("{}")
    resolved = groot_job.resolve_config(CONFIG, tmp_path / "ds", tmp_path / "in", None)

    assert groot_job.missing_inputs(resolved) == [
        str(tmp_path / "ds/PickPlaceCounterToCabinet"), str(tmp_path / "in/advantage_labels.parquet"),
    ]


def test_each_mode_gets_its_own_gpu_output_and_wandb_run(tmp_path):
    commands = groot_job.build_commands(
        ["sl", "recap", "recap_plus"], [0, 1, 2], tmp_path / "cfg.yaml", JOB, tmp_path / "ckpt", wandb=True
    )

    assert [c["mode"] for c in commands] == ["sl", "recap", "recap_plus"]
    assert [c["env"]["CUDA_VISIBLE_DEVICES"] for c in commands] == ["0", "1", "2"]
    assert len({c["output_dir"] for c in commands}) == 3
    recap = commands[1]["argv"]
    assert recap[recap.index("--mode") + 1] == "recap"
    assert recap[recap.index("--output-dir") + 1] == str(tmp_path / "ckpt/recap")
    assert recap[recap.index("--wandb-run-name") + 1] == f"{JOB}-recap"
    assert "--resume" not in recap and "--max-steps" not in recap
    assert commands[2]["env"]["WANDB_RUN_ID"] == f"{JOB}-recap_plus"
    assert all(c["env"]["WANDB_RUN_GROUP"] == JOB for c in commands)


def test_a_restored_checkpoint_resumes_only_its_own_mode(tmp_path):
    (tmp_path / "ckpt/recap/checkpoint-250").mkdir(parents=True)
    commands = groot_job.build_commands(
        ["sl", "recap"], [0, 1], tmp_path / "cfg.yaml", JOB, tmp_path / "ckpt", max_steps=20, audit_only=True
    )

    assert "--resume" not in commands[0]["argv"] and "--resume" in commands[1]["argv"]
    assert all("--max-steps" in c["argv"] and "--audit-only" in c["argv"] and "--wandb" not in c["argv"] for c in commands)


class FakeProcess:
    def __init__(self, text, returncode):
        self.stdout = io.StringIO(text)
        self.returncode = returncode
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True


def fake_commands(modes):
    return [{"mode": m, "gpu": i, "argv": ["x", m], "env": {}} for i, m in enumerate(modes)]


def test_output_is_prefixed_and_a_failure_does_not_stop_the_others():
    processes = {"sl": FakeProcess("loss 1\n", 0), "recap": FakeProcess("oom\n", 1), "recap_plus": FakeProcess("loss 2\n", 0)}
    stream = io.StringIO()

    results = groot_job.run_all(
        fake_commands(processes), popen=lambda argv, **_: processes[argv[1]], stream=stream, poll_seconds=0
    )

    assert {mode: r["returncode"] for mode, r in results.items()} == {"sl": 0, "recap": 1, "recap_plus": 0}
    assert {mode: r["gpu"] for mode, r in results.items()} == {"sl": 0, "recap": 1, "recap_plus": 2}
    lines = stream.getvalue().splitlines()
    assert "[sl] loss 1" in lines and "[recap] oom" in lines and "[recap_plus] loss 2" in lines


def test_stop_event_terminates_running_children():
    class Running(FakeProcess):
        def poll(self):
            return 143 if self.terminated else None

    process = Running("", None)
    stop = threading.Event()
    stop.set()

    results = groot_job.run_all(fake_commands(["sl"]), popen=lambda *a, **k: process, stream=io.StringIO(), stop=stop, poll_seconds=0)

    assert process.terminated and results["sl"]["returncode"] == 143


def test_groot_request_runs_the_parallel_job_on_the_big_instance():
    request = build_groot_job_request(launch_config(), job_name=JOB, extra_args=["--max-steps", "20"], environment={"A": "b"})

    spec = request["AlgorithmSpecification"]
    assert spec["ContainerEntrypoint"] == ["bash", "-c", GROOT_ENTRYPOINT_SCRIPT, "groot"]
    assert "open_badger.launch.groot_job" in GROOT_ENTRYPOINT_SCRIPT
    assert spec["ContainerArguments"] == ["--config", "configs/training/vla/groot.yaml", "--wandb", "--max-steps", "20"]
    assert request["ResourceConfig"] == {"InstanceType": "ml.g6e.12xlarge", "InstanceCount": 1, "VolumeSizeInGB": 500}
    assert "EnableManagedSpotTraining" not in request
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in request["InputDataConfig"]}
    assert channels["dataset"] == "s3://b/ob/groot/datasets"
    assert channels["inputs"] == job_s3_uris(launch_config(), JOB)["inputs"] + "/"
    assert set(channels) == {"dataset", "code", "inputs"}


def test_input_files_come_from_the_training_config(tmp_path):
    (tmp_path / "configs/training/vla").mkdir(parents=True)
    (tmp_path / "configs/training/vla/groot.yaml").write_text(yaml.safe_dump(CONFIG))

    assert groot_input_files(launch_config(), tmp_path) == {
        "subset.json": tmp_path / "outputs/groot/subset.json",
        "advantage_labels.parquet": tmp_path / "outputs/advantage_labels/advantage_labels.parquet",
    }


def test_batch_override_is_passed_to_the_run(tmp_path):
    plain, small = (
        groot_job.build_commands(["recap"], [0], tmp_path / "c.yaml", JOB, tmp_path, batch=batch)[0]["argv"] for batch in (None, (8, 4))
    )

    assert "--micro-batch-size" not in plain
    assert small[small.index("--micro-batch-size") + 1] == "8" and small[small.index("--grad-accumulation") + 1] == "4"


def test_run_all_reports_out_of_memory():
    processes = {"recap": FakeProcess("RuntimeError: CUDA out of memory. Tried to allocate\n", 1)}

    results = groot_job.run_all(fake_commands(processes), popen=lambda argv, **_: processes[argv[1]], stream=io.StringIO(), poll_seconds=0)

    assert results["recap"]["oom"] is True and results["recap"]["returncode"] == 1


def sequential_runner(outcomes, calls):
    def runner(commands):
        mode = commands[0]["mode"]
        calls.append((mode, commands[0]["argv"]))
        returncode, oom = outcomes[mode].pop(0)
        return {mode: {"gpu": 0, "returncode": returncode, "seconds": 1.0, "oom": oom}}

    return runner


def test_sequential_runs_in_order_and_retries_only_out_of_memory(tmp_path):
    calls = []
    outcomes = {"sl": [(0, False)], "recap": [(1, True), (0, False)], "recap_plus": [(1, False)]}

    results = groot_job.run_sequential(
        ["sl", "recap", "recap_plus"], 0, tmp_path / "c.yaml", JOB, tmp_path, fallback=(8, 4), runner=sequential_runner(outcomes, calls)
    )

    assert [mode for mode, _ in calls] == ["sl", "recap", "recap", "recap_plus"]
    assert "--micro-batch-size" not in calls[1][1] and "--micro-batch-size" in calls[2][1]
    assert results["recap"]["returncode"] == 0 and results["recap"]["attempts"] == 2 and results["recap"]["batch"] == (8, 4)
    assert results["sl"]["attempts"] == 1
    assert results["recap_plus"]["returncode"] == 1 and results["recap_plus"]["attempts"] == 1


def test_sequential_stops_retrying_after_one_fallback(tmp_path):
    calls = []
    outcomes = {"recap": [(1, True), (1, True)]}

    results = groot_job.run_sequential(
        ["recap"], 0, tmp_path / "c.yaml", JOB, tmp_path, fallback=(8, 4), runner=sequential_runner(outcomes, calls)
    )

    assert len(calls) == 2 and results["recap"]["returncode"] == 1 and results["recap"]["attempts"] == 2
