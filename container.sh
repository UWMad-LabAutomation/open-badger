#!/usr/bin/env bash

# Build and run the Open Badger development container.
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

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --runtime=nvidia \
            -e NVIDIA_VISIBLE_DEVICES=all \
            -e HF_HOME=/workspace/open-badger/.cache/huggingface \
            -e TRITON_CACHE_DIR=/workspace/open-badger/.cache/triton \
            -e WANDB_API_KEY \
            -e WANDB_DIR=/workspace/open-badger/outputs/wandb \
            "${camera_devices[@]}" \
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
