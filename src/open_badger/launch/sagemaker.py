"""Build SageMaker training-job requests that run ``badger train`` in the project image.

The image carries the dependencies; the project code is shipped separately as an S3
tarball and unpacked at job start, so editing code does not require rebuilding and
re-pushing the large image. Nothing here talks to AWS: it only builds request data.
"""

from __future__ import annotations

import tarfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

IMAGE_ROOT = "/workspace/open-badger"
DATASET_DIR = "/opt/ml/input/data/dataset"
INPUTS_DIR = "/opt/ml/input/data/inputs"
CODE_ARCHIVE = "/opt/ml/input/data/code/code.tar.gz"
CHECKPOINT_DIR = "/opt/ml/checkpoints"
OUTPUT_DATA_DIR = "/opt/ml/output/data"
PACKAGED_DIRECTORIES = ("src", "configs")
SECRET_ENVIRONMENT = ("WANDB_API_KEY", "HF_TOKEN")
REQUIRED_FIELDS = ("region", "role_arn", "image_uri", "s3.bucket", "s3.dataset_uri")


def load_launch_config(path: str | Path) -> dict[str, Any]:
    """Launch settings from a YAML file."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Launch config must contain a YAML mapping: {path}")
    return loaded


def _lookup(config: Mapping[str, Any], dotted: str) -> Any:
    value: Any = config
    for part in dotted.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    return value


def missing_fields(config: Mapping[str, Any]) -> list[str]:
    """Required settings that are unset (null or empty)."""
    return [field for field in REQUIRED_FIELDS if not _lookup(config, field)]


def make_job_name(now: datetime | None = None) -> str:
    """A SageMaker-valid (<=63 chars, alphanumeric and hyphens) timestamped job name."""
    return "open-badger-" + (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")


def job_s3_uris(config: Mapping[str, Any], job_name: str) -> dict[str, str]:
    """S3 locations of a job's code tarball, output and checkpoints."""
    base = f"s3://{_lookup(config, 's3.bucket') or '<bucket>'}/" + str(
        _lookup(config, "s3.prefix") or "open-badger"
    ).strip("/")
    return {
        "code": f"{base}/jobs/{job_name}/code/code.tar.gz",
        "inputs": f"{base}/jobs/{job_name}/inputs",
        "output": f"{base}/jobs/{job_name}/output",
        "checkpoints": f"{base}/jobs/{job_name}/checkpoints",
    }


def package_code(root: str | Path, destination: str | Path) -> Path:
    """Write a tar.gz of ``src/`` and ``configs/`` (no caches or egg-info)."""
    root_path = Path(root)

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if "__pycache__" in parts or any(part.endswith(".egg-info") for part in parts):
            return None
        return info

    destination_path = Path(destination)
    with tarfile.open(destination_path, "w:gz") as archive:
        for directory in PACKAGED_DIRECTORIES:
            archive.add(root_path / directory, arcname=directory, filter=keep)
    return destination_path


def build_train_args(
    config: Mapping[str, Any],
    job_name: str,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """``badger train`` arguments mapping the job onto SageMaker's /opt/ml paths."""
    training = config.get("training", {}) or {}
    wandb = config.get("wandb", {}) or {}
    args = [
        "--config", str(training.get("config", "configs/training/vla/molmoact2.yaml")),
        "--backend", "local",
        "--dataset-id", "local",
        "--data-root", DATASET_DIR,
        "--checkpoint-dir", CHECKPOINT_DIR,
        # A spot restart reuses the job name, so checkpoints restored from S3 are resumed.
        "--resume-from", "auto",
        "--tensorboard", "--tensorboard-dir", f"{OUTPUT_DATA_DIR}/tensorboard",
    ]
    if wandb.get("enabled", False):
        args += ["--wandb", "--wandb-run-id", job_name]
        if wandb.get("project"):
            args += ["--wandb-project", str(wandb["project"])]
        if wandb.get("group"):
            args += ["--wandb-group", str(wandb["group"])]
    args += [str(arg) for arg in training.get("args", []) or []]
    args += [str(arg) for arg in extra_args]
    return args


# ``bash -c SCRIPT train ARGS...`` makes each ContainerArguments element a separate "$@" word, so
# the script stays short. SageMaker limits every entrypoint/argument element to 256 characters.
ENTRYPOINT_SCRIPT = (
    f"set -euo pipefail; cd {IMAGE_ROOT}; rm -rf src/open_badger configs; "
    f'tar -xzf {CODE_ARCHIVE} -C {IMAGE_ROOT}; exec python3 -m open_badger train "$@"'
)
GROOT_ENTRYPOINT_SCRIPT = (
    f"set -euo pipefail; cd {IMAGE_ROOT}; rm -rf src/open_badger configs; "
    f'tar -xzf {CODE_ARCHIVE} -C {IMAGE_ROOT}; exec python3 -m open_badger.launch.groot_job "$@"'
)
GROOT_INPUT_FILES = {"subset": "subset.json", "labels": "advantage_labels.parquet"}
MAX_CONTAINER_ARGUMENT_CHARS = 256
MAX_ENVIRONMENT_VALUE_CHARS = 512


def validate_request_limits(request: Mapping[str, Any]) -> None:
    """Reject values SageMaker's API would refuse, so failures show up in a dry run."""
    spec = request["AlgorithmSpecification"]
    too_long = [
        item[:60] + "..."
        for item in [*spec["ContainerEntrypoint"], *spec["ContainerArguments"]]
        if len(item) > MAX_CONTAINER_ARGUMENT_CHARS
    ]
    if too_long:
        raise ValueError(
            f"SageMaker limits each container entrypoint/argument to "
            f"{MAX_CONTAINER_ARGUMENT_CHARS} characters; too long: {too_long}"
        )
    long_env = [
        name for name, value in request.get("Environment", {}).items()
        if len(value) > MAX_ENVIRONMENT_VALUE_CHARS
    ]
    if long_env:
        raise ValueError(
            f"SageMaker limits environment values to {MAX_ENVIRONMENT_VALUE_CHARS} characters: {long_env}"
        )


def build_environment(
    config: Mapping[str, Any],
    job_name: str,
    *,
    host_environment: Mapping[str, str] | None = None,
    git_sha: str | None = None,
) -> dict[str, str]:
    """Container environment; secrets are copied from the submitting host's environment."""
    host = host_environment or {}
    image_uri = str(config.get("image_uri") or "")
    environment = {
        "OPEN_BADGER_LAUNCHER": "sagemaker",
        "OPEN_BADGER_RUN_ID": job_name,
        "OPEN_BADGER_JOB_NAME": job_name,
        "OPEN_BADGER_INSTANCE_TYPE": str(config.get("instance_type", "")),
        "OPEN_BADGER_IMAGE_TAG": image_uri.rsplit(":", 1)[-1] if ":" in image_uri else "",
        "HF_HOME": "/opt/ml/hf_cache",
        "TRITON_CACHE_DIR": "/opt/ml/triton_cache",
        "WANDB_DIR": f"{OUTPUT_DATA_DIR}/wandb",
    }
    if git_sha:
        environment["OPEN_BADGER_GIT_SHA"] = git_sha
    environment.update({str(k): str(v) for k, v in (config.get("environment") or {}).items()})
    wanted = list(SECRET_ENVIRONMENT) if (config.get("wandb") or {}).get("enabled") else ["HF_TOKEN"]
    for name in wanted:
        if host.get(name):
            environment[name] = host[name]
    return {key: value for key, value in environment.items() if value != ""}


def build_training_job_request(
    config: Mapping[str, Any],
    *,
    job_name: str,
    extra_args: Sequence[str] = (),
    environment: Mapping[str, str] | None = None,
    entrypoint: Sequence[str] | None = None,
    arguments: Sequence[str] | None = None,
    extra_channels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``CreateTrainingJob`` request. Unset required fields become ``<name>`` placeholders.

    By default the job runs ``badger train``; ``entrypoint``, ``arguments`` and ``extra_channels`` replace that command
    and add input channels (see ``build_groot_job_request``).
    """
    uris = job_s3_uris(config, job_name)
    spot = config.get("spot", {}) or {}
    max_runtime = int(config.get("max_runtime_seconds", 43200))
    stopping = {"MaxRuntimeInSeconds": max_runtime}
    if spot.get("enabled", False):
        stopping["MaxWaitTimeInSeconds"] = max(
            int(spot.get("max_wait_seconds", 2 * max_runtime)), max_runtime
        )

    def channel(name: str, uri: str) -> dict[str, Any]:
        return {
            "ChannelName": name,
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": uri,
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
            "InputMode": "File",
        }

    request: dict[str, Any] = {
        "TrainingJobName": job_name,
        "RoleArn": config.get("role_arn") or "<role_arn>",
        "AlgorithmSpecification": {
            "TrainingImage": config.get("image_uri") or "<image_uri>",
            "TrainingInputMode": "File",
            "ContainerEntrypoint": list(entrypoint) if entrypoint else ["bash", "-c", ENTRYPOINT_SCRIPT, "train"],
            "ContainerArguments": list(arguments) if arguments is not None else build_train_args(config, job_name, extra_args),
        },
        "InputDataConfig": [
            channel("dataset", _lookup(config, "s3.dataset_uri") or "<s3.dataset_uri>"),
            channel("code", uris["code"]),
            *(channel(name, uri) for name, uri in (extra_channels or {}).items()),
        ],
        "OutputDataConfig": {"S3OutputPath": uris["output"]},
        "ResourceConfig": {
            "InstanceType": str(config.get("instance_type", "ml.g6e.xlarge")),
            "InstanceCount": int(config.get("instance_count", 1)),
            "VolumeSizeInGB": int(config.get("volume_size_gb", 200)),
        },
        "StoppingCondition": stopping,
        "CheckpointConfig": {"S3Uri": uris["checkpoints"], "LocalPath": CHECKPOINT_DIR},
        "Environment": dict(environment or {}),
        "Tags": [{"Key": "project", "Value": "open-badger"}],
    }
    if spot.get("enabled", False):
        request["EnableManagedSpotTraining"] = True
    validate_request_limits(request)
    return request


def build_groot_args(config: Mapping[str, Any], extra_args: Sequence[str] = ()) -> list[str]:
    """``groot_job`` arguments: the training config, W&B on or off, and any extra options."""
    training = config.get("training", {}) or {}
    args = ["--config", str(training.get("config", "configs/training/vla/groot.yaml"))]
    if (config.get("wandb") or {}).get("enabled", False):
        args.append("--wandb")
    args += [str(arg) for arg in training.get("args", []) or []]
    args += [str(arg) for arg in extra_args]
    return args


def groot_input_files(config: Mapping[str, Any], root: str | Path) -> dict[str, Path]:
    """Local files of the ``inputs`` channel, by name in the channel: the episode subset and the advantage labels."""
    training_config = Path(root) / str((config.get("training") or {}).get("config", "configs/training/vla/groot.yaml"))
    data = yaml.safe_load(training_config.read_text(encoding="utf-8"))["data"]
    return {GROOT_INPUT_FILES[key]: Path(root) / str(data[key]) for key in GROOT_INPUT_FILES}


def build_groot_job_request(
    config: Mapping[str, Any],
    *,
    job_name: str,
    extra_args: Sequence[str] = (),
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``CreateTrainingJob`` request of the GR00T job: SL, RECAP and RECAP+ in parallel, one GPU each."""
    return build_training_job_request(
        config,
        job_name=job_name,
        environment=environment,
        entrypoint=["bash", "-c", GROOT_ENTRYPOINT_SCRIPT, "groot"],
        arguments=build_groot_args(config, extra_args),
        extra_channels={"inputs": job_s3_uris(config, job_name)["inputs"] + "/"},
    )


SIM_ENTRYPOINT_SCRIPT = (
    f"set -euo pipefail; cd {IMAGE_ROOT}; rm -rf src/open_badger configs; "
    f'tar -xzf {CODE_ARCHIVE} -C {IMAGE_ROOT}; exec python3 -m open_badger.launch.sim_job "$@"'
)


def _sim_settings(config: Mapping[str, Any], root: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    sim = dict(config.get("sim", {}) or {})
    evaluation = yaml.safe_load((Path(root) / str(sim.get("config", "configs/evaluation/sim.yaml"))).read_text(encoding="utf-8"))
    return sim, evaluation


def sim_policies(config: Mapping[str, Any], root: str | Path) -> list[str]:
    """The policies a sim job evaluates (none for the gate)."""
    sim, evaluation = _sim_settings(config, root)
    if sim.get("mode", "eval") == "gate":
        return []
    return [str(p) for p in sim.get("policies") or evaluation["policies"]]


def build_sim_args(config: Mapping[str, Any], root: str | Path, extra_args: Sequence[str] = ()) -> list[str]:
    """``sim_job`` arguments: the evaluation config, the mode and the policies."""
    sim, _ = _sim_settings(config, root)
    args = ["--config", str(sim.get("config", "configs/evaluation/sim.yaml")), "--mode", str(sim.get("mode", "eval"))]
    policies = sim_policies(config, root)
    if policies:
        args += ["--policies", *policies]
    if sim.get("workers") is not None:
        args += ["--workers", str(sim["workers"])]
    args += [str(arg) for arg in extra_args]
    return args


def sim_input_files(config: Mapping[str, Any], root: str | Path) -> dict[str, Path]:
    """Local files of the ``inputs`` channel: the scene manifest (eval only)."""
    sim, evaluation = _sim_settings(config, root)
    if sim.get("mode", "eval") == "gate":
        return {}
    return {"scenes.json": Path(root) / str(evaluation["scenes"]["manifest"])}


def sim_policy_channels(config: Mapping[str, Any], root: str | Path) -> dict[str, str]:
    """One input channel per evaluated policy with an S3 checkpoint, named after the policy."""
    _, evaluation = _sim_settings(config, root)
    channels = {}
    for name in sim_policies(config, root):
        uri = evaluation["policies"][name].get("checkpoint")
        if uri is not None:
            if not str(uri).startswith("s3://"):
                raise ValueError(f"Policy {name}: a cloud job needs an s3:// checkpoint, got {uri!r}.")
            channels[name] = str(uri).rstrip("/") + "/"
    return channels


def build_sim_job_request(
    config: Mapping[str, Any],
    *,
    job_name: str,
    root: str | Path,
    extra_args: Sequence[str] = (),
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``CreateTrainingJob`` request of the simulation gate or evaluation."""
    channels = {"inputs": job_s3_uris(config, job_name)["inputs"] + "/"} if sim_input_files(config, root) else {}
    channels.update(sim_policy_channels(config, root))
    return build_training_job_request(
        config,
        job_name=job_name,
        environment=environment,
        entrypoint=["bash", "-c", SIM_ENTRYPOINT_SCRIPT, "sim"],
        arguments=build_sim_args(config, root, extra_args),
        extra_channels=channels,
    )


def redact(request: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of the request with secret environment values hidden, for printing."""
    redacted = dict(request)
    environment = dict(redacted.get("Environment", {}))
    for name in environment:
        if any(marker in name.upper() for marker in ("KEY", "TOKEN", "SECRET")):
            environment[name] = "<redacted>"
    redacted["Environment"] = environment
    return redacted
