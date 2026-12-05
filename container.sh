#!/usr/bin/env bash

# Build and run the Open Badger development container.
# Environment: OPEN_BADGER_IMAGE, OPEN_BADGER_CONTAINER, OPEN_BADGER_PLATFORM,
# OPEN_BADGER_GPU_FLAGS (default "--runtime=nvidia"; "--gpus all" on hosts without it).
# Usage:
#   ./container.sh build
#   ./container.sh run
#   ./container.sh run python3 scripts/train.py

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${OPEN_BADGER_IMAGE:-open-badger:dev}"
CONTAINER_NAME="${OPEN_BADGER_CONTAINER:-open-badger-dev}"
BUILD_PLATFORM="${OPEN_BADGER_PLATFORM:-}"

usage() {
    echo "Usage: $0 {build|run} [command...]" >&2
    echo "Environment: OPEN_BADGER_IMAGE, OPEN_BADGER_CONTAINER, OPEN_BADGER_PLATFORM" >&2
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

command="$1"
shift

case "$command" in
    build)
        # Build the image from the repository root so Docker can access the
        # package metadata, source tree, configs, and scripts.
        build_args=(
            --file "$ROOT_DIR/tools/docker/Dockerfile"
            --tag "$IMAGE_NAME"
        )
        if [[ -n "$BUILD_PLATFORM" ]]; then
            build_args+=(--platform "$BUILD_PLATFORM")
        fi
        docker build "${build_args[@]}" "$ROOT_DIR"
        ;;

    run)
        if [[ $# -eq 0 ]]; then
            set -- bash
        fi

        mkdir -p "$ROOT_DIR/.cache/huggingface" "$ROOT_DIR/.cache/triton"
        camera_devices=()
        for device in /dev/video*; do
            [[ -e "$device" ]] || continue
            camera_devices+=(--device "$device:$device")
        done

        # Allocate a TTY only when attached to one, so SSH/cron/CI launches (EC2) work.
        tty_flags=(-i)
        if [[ -t 0 && -t 1 ]]; then
            tty_flags=(-it)
        fi
        # Hosts without the legacy nvidia runtime (some EC2 AMIs) can set
        # OPEN_BADGER_GPU_FLAGS="--gpus all".
        read -r -a gpu_flags <<< "${OPEN_BADGER_GPU_FLAGS:---runtime=nvidia}"

        # Share AWS credentials/config (read-only) so cloud_jobs.py can run in the container.
        aws_flags=()
        if [[ -d "$HOME/.aws" ]]; then
            aws_flags+=(--volume "$HOME/.aws:/root/.aws:ro")
        fi

        docker run --rm "${tty_flags[@]}" \
            --name "$CONTAINER_NAME" \
            --network host \
            "${gpu_flags[@]}" \
            -e NVIDIA_VISIBLE_DEVICES=all \
            -e HF_HOME=/workspace/open-badger/.cache/huggingface \
            -e TRITON_CACHE_DIR=/workspace/open-badger/.cache/triton \
            -e WANDB_API_KEY \
            -e WANDB_MODE \
            -e WANDB_PROJECT \
            -e WANDB_ENTITY \
            -e HF_TOKEN \
            -e AWS_PROFILE \
            -e AWS_DEFAULT_REGION \
            -e AWS_ACCESS_KEY_ID \
            -e AWS_SECRET_ACCESS_KEY \
            -e AWS_SESSION_TOKEN \
            -e OPEN_BADGER_RUN_ID \
            -e OPEN_BADGER_LAUNCHER \
            -e OPEN_BADGER_INSTANCE_TYPE \
            -e OPEN_BADGER_IMAGE_TAG \
            -e OPEN_BADGER_GIT_SHA \
            -e WANDB_DIR=/workspace/open-badger/outputs/wandb \
            "${camera_devices[@]}" \
            "${aws_flags[@]}" \
            --volume "$ROOT_DIR:/workspace/open-badger" \
            --workdir /workspace/open-badger \
            "$IMAGE_NAME" \
            "$@"
        ;;

    *)
        usage
        exit 2
        ;;
esac
