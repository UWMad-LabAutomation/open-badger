"""Stage data and submit training jobs to cloud compute.

SageMaker is implemented; CHTC is not. Every command is a dry run that prints what it
would do and makes no AWS calls unless ``--submit`` is passed.

  python3 scripts/cloud_jobs.py stage-data --dataset-dir datasets/<name> --s3-uri s3://bucket/path
  python3 scripts/cloud_jobs.py sagemaker --config configs/launch/sagemaker.yaml -- --max-updates 500
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from open_badger.launch.sagemaker import (
    build_environment,
    build_training_job_request,
    job_s3_uris,
    load_launch_config,
    make_job_name,
    missing_fields,
    package_code,
    redact,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAUNCH_CONFIG = REPOSITORY_ROOT / "configs/launch/sagemaker.yaml"

ClientFactory = Callable[..., Any]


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
) -> int:
    config = load_launch_config(args.config)
    if args.max_runtime_seconds is not None:
        config["max_runtime_seconds"] = args.max_runtime_seconds
    job_name = args.job_name or make_job_name()
    environment = build_environment(
        config, job_name, host_environment=host_environment, git_sha=git_sha(REPOSITORY_ROOT)
    )
    request = build_training_job_request(
        config, job_name=job_name, extra_args=args.train_args, environment=environment
    )
    missing = missing_fields(config)
    wandb_enabled = bool((config.get("wandb") or {}).get("enabled"))
    if wandb_enabled and "WANDB_API_KEY" not in environment:
        missing.append("WANDB_API_KEY (environment variable)")

    print(json.dumps(redact(request), indent=2))
    print(f"\nCode archive -> {job_s3_uris(config, job_name)['code']}")
    if missing:
        print(f"\nMissing required settings: {', '.join(missing)}", file=sys.stderr)
    if not args.submit:
        print("\nDry run: nothing uploaded or submitted. Pass --submit to launch (this costs money).")
        return 0
    if missing:
        return 2

    region = config["region"]
    bucket, key = _split_s3_uri(job_s3_uris(config, job_name)["code"])
    with tempfile.TemporaryDirectory() as scratch:
        archive = package_code(REPOSITORY_ROOT, Path(scratch) / "code.tar.gz")
        client_factory("s3", region_name=region).upload_file(str(archive), bucket, key)
    client_factory("sagemaker", region_name=region).create_training_job(**request)
    print(f"\nSubmitted training job {job_name} in {region}.")
    print(f"  aws sagemaker describe-training-job --training-job-name {job_name} --region {region}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    stage = commands.add_parser("stage-data", help="Upload a dataset directory to S3.")
    stage.add_argument("--dataset-dir", type=Path, required=True)
    stage.add_argument("--s3-uri", required=True, help="Destination, e.g. s3://bucket/prefix/dataset.")
    stage.add_argument("--region")
    stage.add_argument("--submit", action="store_true", help="Actually upload (default: dry run).")

    sagemaker = commands.add_parser("sagemaker", help="Submit a SageMaker training job.")
    sagemaker.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    sagemaker.add_argument("--job-name", help="Defaults to a timestamped open-badger-... name.")
    sagemaker.add_argument(
        "--max-runtime-seconds",
        type=int,
        help="Override the config's runtime cap; SageMaker stops the job when it is reached. "
        "Use a small value (for example 1800) for probes.",
    )
    sagemaker.add_argument("--submit", action="store_true", help="Actually launch (default: dry run).")
    sagemaker.add_argument(
        "train_args", nargs="*", help="Extra scripts/train.py arguments, after a literal --."
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client_factory: ClientFactory = _default_client,
    host_environment: dict[str, str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stage-data":
        return stage_data(args, client_factory)
    return submit_sagemaker(
        args, client_factory, dict(os.environ if host_environment is None else host_environment)
    )


if __name__ == "__main__":
    raise SystemExit(main())
