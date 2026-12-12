"""Stage data and submit training jobs to cloud compute.

SageMaker is implemented; CHTC is not. Every command is a dry run that prints what it
would do and makes no AWS calls unless ``--submit`` is passed.

  badger cloud stage-data --dataset-dir datasets/<name> --s3-uri s3://bucket/path
  badger cloud sagemaker --config configs/launch/sagemaker.yaml -- --max-updates 500
  badger cloud groot -- --max-steps 20          # SL, RECAP and RECAP+ in parallel, one GPU each
  badger cloud sim --config configs/launch/sim_gate.yaml   # simulation replay gate, then configs/launch/sim.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from open_badger.launch.sagemaker import (
    build_environment,
    build_groot_job_request,
    build_sim_job_request,
    build_training_job_request,
    groot_input_files,
    job_s3_uris,
    load_launch_config,
    make_job_name,
    missing_fields,
    package_code,
    redact,
    sim_input_files,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LAUNCH_CONFIG = REPOSITORY_ROOT / "configs/launch/sagemaker.yaml"
DEFAULT_GROOT_LAUNCH_CONFIG = REPOSITORY_ROOT / "configs/launch/groot.yaml"
DEFAULT_SIM_LAUNCH_CONFIG = REPOSITORY_ROOT / "configs/launch/sim.yaml"

ClientFactory = Callable[..., Any]
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
TERMINAL_STATUSES = {"Completed", "Failed", "Stopped"}
EXPIRED_CREDENTIAL_CODES = {"ExpiredToken", "ExpiredTokenException", "RequestExpired"}


def _default_client(service: str, **kwargs: Any) -> Any:
    import boto3

    return boto3.client(service, **kwargs)


def git_sha(root: Path) -> str | None:
    """Short commit hash, suffixed ``-dirty`` when the tree has uncommitted changes.

    ``safe.directory=*`` lets git read a repo owned by another user, as when run in a container
    against a mounted checkout.
    """
    try:
        sha = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def _split_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected an s3:// URI, got {uri!r}.")
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key.strip("/")


def stage_data(args: argparse.Namespace, client_factory: ClientFactory) -> int:
    """Upload a dataset directory to S3 (dry run unless ``--submit``)."""
    files = sorted(path for path in args.dataset_dir.rglob("*") if path.is_file())
    if not files:
        print(f"No files under {args.dataset_dir}.", file=sys.stderr)
        return 1
    total = sum(path.stat().st_size for path in files)
    bucket, prefix = _split_s3_uri(args.s3_uri)
    print(f"{len(files)} files, {total / 1e9:.2f} GB: {args.dataset_dir} -> {args.s3_uri}")
    if not args.submit:
        print("Dry run: nothing uploaded. Pass --submit to upload.")
        return 0
    s3 = client_factory("s3", region_name=args.region)
    for path in files:
        key = "/".join(part for part in (prefix, path.relative_to(args.dataset_dir).as_posix()) if part)
        s3.upload_file(str(path), bucket, key)
    print(f"Uploaded to {args.s3_uri}")
    return 0


def submit_sagemaker(
    args: argparse.Namespace,
    client_factory: ClientFactory,
    host_environment: dict[str, str],
) -> tuple[int, str | None]:
    """Build (and with ``--submit``, launch) the job: ``(exit code, job name if submitted)``."""
    config = load_launch_config(args.config)
    if args.max_runtime_seconds is not None:
        config["max_runtime_seconds"] = args.max_runtime_seconds
    job_name = args.job_name or make_job_name()
    environment = build_environment(
        config, job_name, host_environment=host_environment, git_sha=git_sha(REPOSITORY_ROOT)
    )
    if args.command == "sim":
        request = build_sim_job_request(config, job_name=job_name, root=REPOSITORY_ROOT, extra_args=args.train_args, environment=environment)
        inputs = sim_input_files(config, REPOSITORY_ROOT)
    elif args.command == "groot":
        request = build_groot_job_request(config, job_name=job_name, extra_args=args.train_args, environment=environment)
        inputs = groot_input_files(config, REPOSITORY_ROOT)
    else:
        request = build_training_job_request(config, job_name=job_name, extra_args=args.train_args, environment=environment)
        inputs = {}
    missing = missing_fields(config)
    missing += [f"input file {path}" for path in inputs.values() if not path.is_file()]
    wandb_enabled = bool((config.get("wandb") or {}).get("enabled"))
    if wandb_enabled and "WANDB_API_KEY" not in environment:
        missing.append("WANDB_API_KEY (environment variable)")

    print(json.dumps(redact(request), indent=2))
    print(f"\nCode archive -> {job_s3_uris(config, job_name)['code']}")
    for name, path in inputs.items():
        print(f"Input {path} -> {job_s3_uris(config, job_name)['inputs']}/{name}")
    if missing:
        print(f"\nMissing required settings: {', '.join(missing)}", file=sys.stderr)
    if not args.submit:
        print("\nDry run: nothing uploaded or submitted. Pass --submit to launch (this costs money).")
        return 0, None
    if missing:
        return 2, None

    region = config["region"]
    bucket, key = _split_s3_uri(job_s3_uris(config, job_name)["code"])
    with tempfile.TemporaryDirectory() as scratch:
        archive = package_code(REPOSITORY_ROOT, Path(scratch) / "code.tar.gz")
        client_factory("s3", region_name=region).upload_file(str(archive), bucket, key)
    if inputs:
        input_bucket, input_prefix = _split_s3_uri(job_s3_uris(config, job_name)["inputs"])
        for name, path in inputs.items():
            client_factory("s3", region_name=region).upload_file(str(path), input_bucket, f"{input_prefix}/{name}")
    client_factory("sagemaker", region_name=region).create_training_job(**request)
    print(f"\nSubmitted training job {job_name} in {region}.")
    print(f"  aws sagemaker describe-training-job --training-job-name {job_name} --region {region}")
    return 0, job_name


def _log_events(logs: Any, job_name: str, start_ms: int) -> list[dict[str, Any]]:
    """Events from the job's CloudWatch streams at or after ``start_ms`` (empty until they exist)."""
    events: list[dict[str, Any]] = []
    token = None
    while True:
        kwargs: dict[str, Any] = {
            "logGroupName": LOG_GROUP,
            "logStreamNamePrefix": job_name,
            "startTime": start_ms,
            "interleaved": True,
        }
        if token:
            kwargs["nextToken"] = token
        try:
            page = logs.filter_log_events(**kwargs)
        except Exception as error:  # noqa: BLE001 - the group/stream appear once the container starts
            if getattr(error, "response", {}).get("Error", {}).get("Code") == "ResourceNotFoundException":
                return events
            raise
        events.extend(page.get("events", []))
        token = page.get("nextToken")
        if not token:
            return events


def follow_job(
    job_name: str,
    region: str,
    client_factory: ClientFactory,
    *,
    poll_seconds: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Stream status changes and container logs to the terminal until the job finishes.

    Returns 0 if the job completed, 1 if it failed or was stopped, 3 if the AWS credentials
    expired, and 130 if interrupted with Ctrl-C (the job keeps running; reattach with
    ``follow``).
    """
    sagemaker = client_factory("sagemaker", region_name=region)
    logs = client_factory("logs", region_name=region)
    seen_transitions: set[tuple[Any, Any]] = set()
    last_ms, seen_at_last = 0, set()

    def drain_logs() -> None:
        nonlocal last_ms, seen_at_last
        for event in _log_events(logs, job_name, last_ms):
            if event["timestamp"] == last_ms and event["eventId"] in seen_at_last:
                continue
            if event["timestamp"] > last_ms:
                last_ms, seen_at_last = event["timestamp"], set()
            seen_at_last.add(event["eventId"])
            print(event["message"].rstrip(), flush=True)

    try:
        while True:
            job = sagemaker.describe_training_job(TrainingJobName=job_name)
            for step in job.get("SecondaryStatusTransitions", []):
                key = (step["Status"], step["StartTime"])
                if key not in seen_transitions:
                    seen_transitions.add(key)
                    print(f"[status {step['StartTime']:%H:%M:%S}] {step['Status']}: "
                          f"{step.get('StatusMessage', '')}", flush=True)
            drain_logs()
            if job["TrainingJobStatus"] in TERMINAL_STATUSES:
                drain_logs()
                break
            sleep(poll_seconds)
    except Exception as error:  # noqa: BLE001 - only expired credentials are handled here
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code not in EXPIRED_CREDENTIAL_CODES:
            raise
        print(f"\nAWS credentials expired; job {job_name} is unaffected and keeps running. "
              "Sign in again and reattach:\n  aws login\n"
              f"  tools/aws/run.sh badger cloud follow {job_name}")
        return 3
    except KeyboardInterrupt:
        print(f"\nDetached; job {job_name} keeps running (and billing). Reattach with:\n"
              f"  badger cloud follow {job_name}\nStop it with:\n"
              f"  aws sagemaker stop-training-job --training-job-name {job_name} --region {region}")
        return 130
    status = job["TrainingJobStatus"]
    print(f"\nJob {job_name} {status}: {job.get('SecondaryStatus')}", end="")
    if job.get("FailureReason"):
        print(f"\n  failure reason: {job['FailureReason']}", end="")
    print(f"\n  training time: {job.get('TrainingTimeInSeconds', '?')} s, "
          f"billable: {job.get('BillableTimeInSeconds', '?')} s")
    return 0 if status == "Completed" else 1


def build_parser() -> argparse.ArgumentParser:
    """Parser of the ``stage-data``, ``sagemaker`` and ``follow`` commands."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    stage = commands.add_parser("stage-data", help="Upload a dataset directory to S3.")
    stage.add_argument("--dataset-dir", type=Path, required=True)
    stage.add_argument("--s3-uri", required=True, help="Destination, e.g. s3://bucket/prefix/dataset.")
    stage.add_argument("--region")
    stage.add_argument("--submit", action="store_true", help="Actually upload (default: dry run).")

    for name, summary, default_config, extra in (
        ("sagemaker", "Submit a SageMaker training job.", DEFAULT_LAUNCH_CONFIG, "badger train"),
        ("groot", "Submit the GR00T job: SL, RECAP and RECAP+ in parallel, one GPU each.", DEFAULT_GROOT_LAUNCH_CONFIG, "groot_job"),
        ("sim", "Submit the simulation replay gate or policy evaluation.", DEFAULT_SIM_LAUNCH_CONFIG, "sim_job"),
    ):
        submit = commands.add_parser(name, help=summary)
        submit.add_argument("--config", type=Path, default=default_config)
        submit.add_argument("--job-name", help="Defaults to a timestamped open-badger-... name.")
        submit.add_argument(
            "--max-runtime-seconds",
            type=int,
            help="Override the config's runtime cap; SageMaker stops the job when it is reached. "
            "Use a small value (for example 1800) for probes.",
        )
        submit.add_argument("--submit", action="store_true", help="Actually launch (default: dry run).")
        submit.add_argument(
            "--follow",
            action="store_true",
            help="After submitting, stream status changes and logs until the job finishes "
            "(Ctrl-C detaches; the job keeps running).",
        )
        submit.add_argument("train_args", nargs="*", help=f"Extra {extra} arguments, after a literal --.")

    follow = commands.add_parser("follow", help="Stream status and logs of a running job.")
    follow.add_argument("job_name")
    follow.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    follow.add_argument("--region", help="Defaults to the launch config's region.")
    follow.add_argument("--poll-seconds", type=float, default=10.0)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client_factory: ClientFactory = _default_client,
    host_environment: dict[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run one cloud-job command; returns the exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "stage-data":
        return stage_data(args, client_factory)
    if args.command == "follow":
        region = args.region or load_launch_config(args.config)["region"]
        return follow_job(args.job_name, region, client_factory, poll_seconds=args.poll_seconds, sleep=sleep)
    environment = dict(os.environ if host_environment is None else host_environment)
    code, job_name = submit_sagemaker(args, client_factory, environment)
    if code == 0 and job_name and args.follow:
        region = load_launch_config(args.config)["region"]
        return follow_job(job_name, region, client_factory, sleep=sleep)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
