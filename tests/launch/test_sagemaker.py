import json
import tarfile
from datetime import UTC, datetime

import pytest
import yaml

from open_badger.launch import jobs as cloud_jobs
from open_badger.launch.sagemaker import (
    ENTRYPOINT_SCRIPT,
    build_environment,
    build_training_job_request,
    make_job_name,
    missing_fields,
    package_code,
    redact,
)

JOB = "open-badger-20261205-120000"


def make_config(**overrides):
    config = {
        "region": "us-east-1",
        "role_arn": "arn:aws:iam::123456789012:role/SageMakerRole",
        "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/open-badger:v1",
        "instance_type": "ml.g6e.xlarge",
        "volume_size_gb": 200,
        "max_runtime_seconds": 3600,
        "spot": {"enabled": True, "max_wait_seconds": 7200},
        "s3": {"bucket": "my-bucket", "prefix": "ob", "dataset_uri": "s3://my-bucket/datasets/d"},
        "training": {"config": "configs/training/critics/recap/qwen3.5-2b.yaml", "args": ["--max-updates", "5"]},
        "wandb": {"enabled": True, "project": "proj", "group": "grp"},
    }
    config.update(overrides)
    return config


def test_job_name_is_sagemaker_valid():
    name = make_job_name(datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC))

    assert name == JOB
    assert len(name) <= 63 and all(c.isalnum() or c == "-" for c in name)


def test_request_maps_the_job_onto_sagemaker_paths():
    request = build_training_job_request(
        make_config(), job_name=JOB, extra_args=["--batch-size", "8"], environment={"A": "b"}
    )

    assert request["TrainingJobName"] == JOB
    assert request["ResourceConfig"] == {
        "InstanceType": "ml.g6e.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 200,
    }
    assert request["EnableManagedSpotTraining"] is True
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 3600, "MaxWaitTimeInSeconds": 7200}
    assert request["CheckpointConfig"] == {
        "S3Uri": f"s3://my-bucket/ob/jobs/{JOB}/checkpoints", "LocalPath": "/opt/ml/checkpoints",
    }
    assert request["OutputDataConfig"] == {"S3OutputPath": f"s3://my-bucket/ob/jobs/{JOB}/output"}
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in request["InputDataConfig"]}
    assert channels == {
        "dataset": "s3://my-bucket/datasets/d",
        "code": f"s3://my-bucket/ob/jobs/{JOB}/code/code.tar.gz",
    }
    assert request["AlgorithmSpecification"]["ContainerEntrypoint"] == [
        "bash", "-c", ENTRYPOINT_SCRIPT, "train",
    ]
    assert request["Environment"] == {"A": "b"}


def test_entrypoint_unpacks_code_then_trains_with_cloud_paths_and_wandb_identity():
    request = build_training_job_request(make_config(), job_name=JOB, extra_args=["--batch-size", "8"])
    spec = request["AlgorithmSpecification"]

    script, args = spec["ContainerEntrypoint"][2], spec["ContainerArguments"]

    assert script.startswith("set -euo pipefail")
    assert "tar -xzf /opt/ml/input/data/code/code.tar.gz -C /workspace/open-badger" in script
    assert script.endswith('exec python3 scripts/train.py "$@"')
    # Every training argument is its own element, in order, with no shell quoting involved.
    assert args[:2] == ["--config", "configs/training/critics/recap/qwen3.5-2b.yaml"]
    assert ["--data-root", "/opt/ml/input/data/dataset"] == args[args.index("--data-root"):][:2]
    assert ["--checkpoint-dir", "/opt/ml/checkpoints"] == args[args.index("--checkpoint-dir"):][:2]
    assert ["--resume-from", "auto"] == args[args.index("--resume-from"):][:2]
    assert ["--wandb-run-id", JOB] == args[args.index("--wandb-run-id"):][:2]
    assert args[-4:] == ["--max-updates", "5", "--batch-size", "8"]


def test_every_container_argument_fits_sagemakers_length_limits():
    request = build_training_job_request(make_config(), job_name=JOB, extra_args=["--batch-size", "8"])
    spec = request["AlgorithmSpecification"]

    assert all(len(item) <= 256 for item in [*spec["ContainerEntrypoint"], *spec["ContainerArguments"]])
    assert len(ENTRYPOINT_SCRIPT) <= 256
    with pytest.raises(ValueError, match="256 characters"):
        build_training_job_request(make_config(), job_name=JOB, extra_args=["x" * 300])
    with pytest.raises(ValueError, match="512 characters"):
        build_training_job_request(make_config(), job_name=JOB, environment={"BIG": "y" * 600})


def test_on_demand_jobs_have_no_spot_settings():
    request = build_training_job_request(make_config(spot={"enabled": False}), job_name=JOB)

    assert "EnableManagedSpotTraining" not in request
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 3600}


def test_wandb_args_are_omitted_when_disabled():
    request = build_training_job_request(make_config(wandb={"enabled": False}), job_name=JOB)

    assert "--wandb" not in request["AlgorithmSpecification"]["ContainerArguments"]


def test_environment_identifies_the_run_and_copies_secrets_from_the_host():
    environment = build_environment(
        make_config(), JOB, host_environment={"WANDB_API_KEY": "k", "HF_TOKEN": "t", "OTHER": "x"},
        git_sha="abc-dirty",
    )

    assert environment["OPEN_BADGER_RUN_ID"] == JOB
    assert environment["OPEN_BADGER_LAUNCHER"] == "sagemaker"
    assert environment["OPEN_BADGER_IMAGE_TAG"] == "v1"
    assert environment["OPEN_BADGER_GIT_SHA"] == "abc-dirty"
    assert environment["WANDB_API_KEY"] == "k" and environment["HF_TOKEN"] == "t"
    assert "OTHER" not in environment
    no_wandb = build_environment(
        make_config(wandb={"enabled": False}), JOB, host_environment={"WANDB_API_KEY": "k"}
    )
    assert "WANDB_API_KEY" not in no_wandb


def test_redact_hides_secrets_without_mutating_the_request():
    request = build_training_job_request(
        make_config(), job_name=JOB, environment={"WANDB_API_KEY": "secret", "HF_TOKEN": "t", "X": "y"}
    )

    shown = redact(request)

    assert shown["Environment"] == {"WANDB_API_KEY": "<redacted>", "HF_TOKEN": "<redacted>", "X": "y"}
    assert request["Environment"]["WANDB_API_KEY"] == "secret"


def test_missing_fields_and_placeholders():
    config = make_config(role_arn=None, s3={"bucket": "b", "dataset_uri": None})

    assert missing_fields(config) == ["role_arn", "s3.dataset_uri"]
    request = build_training_job_request(config, job_name=JOB)
    assert request["RoleArn"] == "<role_arn>"
    assert request["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] == "<s3.dataset_uri>"


def make_repo(root):
    for path in (
        "src/open_badger/__init__.py", "src/open_badger/__pycache__/x.pyc",
        "src/open_badger.egg-info/PKG-INFO", "scripts/train.py", "configs/a.yaml", "datasets/big.bin",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("x")


def test_package_code_ships_source_scripts_and_configs_only(tmp_path):
    make_repo(tmp_path)

    archive = package_code(tmp_path, tmp_path / "code.tar.gz")

    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
    assert {"src/open_badger/__init__.py", "scripts/train.py", "configs/a.yaml"} <= names
    assert not any("__pycache__" in n or "egg-info" in n or n.startswith("datasets") for n in names)


class FakeAws:
    def __init__(self):
        self.uploads, self.jobs, self.created = [], [], []

    def __call__(self, service, **kwargs):
        self.created.append((service, kwargs))
        return self

    def upload_file(self, path, bucket, key):
        self.uploads.append((bucket, key))

    def create_training_job(self, **request):
        self.jobs.append(request)


@pytest.fixture
def launch_env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    monkeypatch.setattr(cloud_jobs, "REPOSITORY_ROOT", repo)
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(make_config()))
    return config_path


def test_sagemaker_dry_run_prints_a_redacted_request_and_makes_no_aws_calls(launch_env, capsys):
    aws = FakeAws()

    code = cloud_jobs.main(
        ["sagemaker", "--config", str(launch_env), "--job-name", JOB, "--", "--max-updates", "9"],
        client_factory=aws, host_environment={"WANDB_API_KEY": "topsecret"},
    )

    out = capsys.readouterr().out
    assert code == 0 and aws.created == []
    assert "topsecret" not in out and "<redacted>" in out
    assert json.loads(out[: out.index("\n\nCode archive")])["TrainingJobName"] == JOB
    printed = json.loads(out[: out.index("\n\nCode archive")])
    assert printed["AlgorithmSpecification"]["ContainerArguments"][-2:] == ["--max-updates", "9"]
    assert "Dry run" in out


def test_sagemaker_submit_uploads_code_then_creates_the_job(launch_env):
    aws = FakeAws()

    code = cloud_jobs.main(
        ["sagemaker", "--config", str(launch_env), "--job-name", JOB, "--submit"],
        client_factory=aws, host_environment={"WANDB_API_KEY": "k"},
    )

    assert code == 0
    assert aws.uploads == [("my-bucket", f"ob/jobs/{JOB}/code/code.tar.gz")]
    assert [s for s, _ in aws.created] == ["s3", "sagemaker"]
    assert all(kwargs == {"region_name": "us-east-1"} for _, kwargs in aws.created)
    assert aws.jobs[0]["TrainingJobName"] == JOB
    assert aws.jobs[0]["Environment"]["WANDB_API_KEY"] == "k"


def test_sagemaker_submit_refuses_missing_settings_or_wandb_key(launch_env, tmp_path, capsys):
    aws = FakeAws()
    no_key = cloud_jobs.main(
        ["sagemaker", "--config", str(launch_env), "--submit"], client_factory=aws, host_environment={}
    )
    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text(yaml.safe_dump(make_config(role_arn=None)))
    no_role = cloud_jobs.main(
        ["sagemaker", "--config", str(incomplete), "--submit"],
        client_factory=aws, host_environment={"WANDB_API_KEY": "k"},
    )

    assert (no_key, no_role) == (2, 2)
    assert aws.created == [] and aws.jobs == []
    assert "WANDB_API_KEY" in capsys.readouterr().err


def test_stage_data_is_a_dry_run_unless_submitted(tmp_path, capsys):
    dataset = tmp_path / "ds"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    (dataset / "data.parquet").write_text("x")
    aws = FakeAws()
    args = ["stage-data", "--dataset-dir", str(dataset), "--s3-uri", "s3://b/p/ds", "--region", "us-east-1"]

    assert cloud_jobs.main(args, client_factory=aws) == 0
    assert aws.uploads == [] and "Dry run" in capsys.readouterr().out
    assert cloud_jobs.main([*args, "--submit"], client_factory=aws) == 0
    assert sorted(aws.uploads) == [("b", "p/ds/data.parquet"), ("b", "p/ds/meta/info.json")]


def test_generated_train_command_is_accepted_by_train_py_and_is_valid_bash():
    import subprocess

    from open_badger.launch.sagemaker import build_train_args
    from open_badger.training.run import build_parser

    args = build_train_args(make_config(), JOB, ["--batch-size", "8"])

    parsed = build_parser().parse_args(args)
    assert parsed.resume_from == "auto" and parsed.wandb is True and parsed.wandb_run_id == JOB
    assert str(parsed.data_root) == "/opt/ml/input/data/dataset" and parsed.batch_size == 8
    spec = build_training_job_request(
        make_config(), job_name=JOB, extra_args=["--batch-size", "8"]
    )["AlgorithmSpecification"]
    assert spec["ContainerArguments"] == args
    assert subprocess.run(["bash", "-n"], input=ENTRYPOINT_SCRIPT, text=True).returncode == 0
    # `bash -c SCRIPT train ARGS` forwards each element as its own word.
    echoed = subprocess.run(
        ["bash", "-c", 'printf "<%s>" "$@"', "train", *spec["ContainerArguments"][:3]],
        capture_output=True, text=True, check=True,
    ).stdout
    assert echoed == "".join(f"<{a}>" for a in args[:3])


def test_max_runtime_flag_caps_the_job_and_the_spot_wait(launch_env, capsys):
    code = cloud_jobs.main(
        ["sagemaker", "--config", str(launch_env), "--job-name", JOB, "--max-runtime-seconds", "900"],
        client_factory=FakeAws(), host_environment={"WANDB_API_KEY": "k"},
    )

    request = json.loads(capsys.readouterr().out.split("\n\nCode archive")[0])
    assert code == 0
    # The spot wait is never below the runtime cap (7200 s configured, so it stays).
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 900, "MaxWaitTimeInSeconds": 7200}


def test_git_sha_reports_commit_and_dirty_state(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    assert cloud_jobs.git_sha(tmp_path) is None            # not a repository
    git("init")
    (tmp_path / "f.txt").write_text("a")
    git("add", ".")
    git("commit", "-m", "init")
    sha = cloud_jobs.git_sha(tmp_path)
    assert sha and not sha.endswith("-dirty")
    (tmp_path / "f.txt").write_text("b")
    assert cloud_jobs.git_sha(tmp_path) == f"{sha}-dirty"


class FakeFollowAws:
    """Scripted SageMaker + CloudWatch clients for streaming tests."""

    def __init__(self, jobs, pages):
        self.jobs, self.pages, self.calls = list(jobs), list(pages), []

    def __call__(self, service, **kwargs):
        self.service = service
        return self

    def describe_training_job(self, TrainingJobName):
        self.calls.append(("describe", TrainingJobName))
        return self.jobs.pop(0) if len(self.jobs) > 1 else self.jobs[0]

    def filter_log_events(self, **kwargs):
        self.calls.append(("logs", kwargs["startTime"]))
        page = self.pages.pop(0) if self.pages else {"events": []}
        if isinstance(page, Exception):
            raise page
        return page


def transition(status, minute, message=""):
    return {"Status": status, "StartTime": datetime(2026, 12, 6, 0, minute, 0, tzinfo=UTC),
            "StatusMessage": message}


def event(event_id, ts, message):
    return {"eventId": event_id, "timestamp": ts, "message": message + "\n"}


def test_follow_streams_transitions_and_logs_once_and_returns_zero_on_success(capsys):
    waiting = {"TrainingJobStatus": "InProgress", "SecondaryStatus": "Starting",
               "SecondaryStatusTransitions": [transition("Starting", 1, "Launching instance")]}
    running = {"TrainingJobStatus": "InProgress", "SecondaryStatus": "Training",
               "SecondaryStatusTransitions": [transition("Starting", 1, "Launching instance"),
                                              transition("Training", 5, "Training image download")]}
    done = {"TrainingJobStatus": "Completed", "SecondaryStatus": "Completed", "TrainingTimeInSeconds": 600,
            "BillableTimeInSeconds": 660,
            "SecondaryStatusTransitions": running["SecondaryStatusTransitions"]}
    aws = FakeFollowAws(
        [waiting, running, done],
        [{"events": []}, {"events": [event("a", 100, "step 1"), event("b", 100, "step 2")]},
         # The second poll re-reports step 2 (same timestamp, same id) plus a new line.
         {"events": [event("b", 100, "step 2"), event("c", 200, "step 3")]}, {"events": []}],
    )

    code = cloud_jobs.follow_job("job", "us-east-1", aws, sleep=lambda _: None)

    out = capsys.readouterr().out
    assert code == 0
    assert out.count("Launching instance") == 1 and out.count("Training image download") == 1
    assert [line for line in out.splitlines() if line.startswith("step")] == ["step 1", "step 2", "step 3"]
    assert "Completed" in out and "training time: 600 s, billable: 660 s" in out


def test_follow_reports_failures_and_tolerates_missing_log_streams(capsys):
    from botocore.exceptions import ClientError

    missing = ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "no group"}}, "FilterLogEvents")
    failed = {"TrainingJobStatus": "Failed", "SecondaryStatus": "Failed",
              "FailureReason": "ClientError: out of memory", "SecondaryStatusTransitions": []}
    aws = FakeFollowAws([failed], [missing, missing])

    code = cloud_jobs.follow_job("job", "us-east-1", aws, sleep=lambda _: None)

    out = capsys.readouterr().out
    assert code == 1 and "failure reason: ClientError: out of memory" in out


def test_follow_ctrl_c_detaches_without_stopping_the_job(capsys):
    running = {"TrainingJobStatus": "InProgress", "SecondaryStatus": "Training",
               "SecondaryStatusTransitions": []}
    aws = FakeFollowAws([running], [])

    def interrupt(_):
        raise KeyboardInterrupt

    code = cloud_jobs.follow_job("job-x", "us-east-1", aws, sleep=interrupt)

    out = capsys.readouterr().out
    assert code == 130 and "keeps running" in out and "follow job-x" in out and "stop-training-job" in out
    assert not any(call[0] == "stop" for call in aws.calls)


def test_submit_with_follow_attaches_to_the_new_job(launch_env, capsys):
    class Aws(FakeAws):
        def describe_training_job(self, TrainingJobName):
            self.created.append(("describe", TrainingJobName))
            return {"TrainingJobStatus": "Completed", "SecondaryStatus": "Completed",
                    "SecondaryStatusTransitions": []}

        def filter_log_events(self, **kwargs):
            return {"events": []}

    aws = Aws()

    code = cloud_jobs.main(
        ["sagemaker", "--config", str(launch_env), "--job-name", JOB, "--submit", "--follow"],
        client_factory=aws, host_environment={"WANDB_API_KEY": "k"}, sleep=lambda _: None,
    )

    assert code == 0 and aws.jobs[0]["TrainingJobName"] == JOB
    assert ("describe", JOB) in aws.created


def test_follow_command_uses_the_config_region(launch_env):
    aws = FakeFollowAws([{"TrainingJobStatus": "Stopped", "SecondaryStatus": "Stopped",
                          "SecondaryStatusTransitions": []}], [])
    seen = []

    def factory(service, **kwargs):
        seen.append(kwargs)
        return aws

    code = cloud_jobs.main(["follow", "job-1", "--config", str(launch_env)], client_factory=factory)

    assert code == 1 and all(kw == {"region_name": "us-east-1"} for kw in seen)


def test_follow_survives_expired_credentials_with_clear_instructions(capsys):
    from botocore.exceptions import ClientError

    class Expired(FakeFollowAws):
        def describe_training_job(self, TrainingJobName):
            raise ClientError({"Error": {"Code": "ExpiredTokenException", "Message": "expired"}},
                              "DescribeTrainingJob")

    code = cloud_jobs.follow_job("job-7", "us-east-1", Expired([{}], []), sleep=lambda _: None)

    out = capsys.readouterr().out
    assert code == 3 and "keeps running" in out and "aws login" in out and "follow job-7" in out


def test_follow_does_not_swallow_other_aws_errors():
    from botocore.exceptions import ClientError

    class Denied(FakeFollowAws):
        def describe_training_job(self, TrainingJobName):
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}},
                              "DescribeTrainingJob")

    with pytest.raises(ClientError, match="AccessDenied"):
        cloud_jobs.follow_job("job", "us-east-1", Denied([{}], []), sleep=lambda _: None)
