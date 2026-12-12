#!/usr/bin/env bash
# One-time AWS setup helpers for Open Badger. Each command prints what it will run first.
#
#   AWS_REGION=us-east-1 ECR_REPO=open-badger tools/aws/bootstrap.sh ecr-push
#       Create the ECR repository if needed, then build, tag and push the image.
#       With OPEN_BADGER_IMAGE_TAG=groot it builds and pushes the GR00T image (container.sh build --groot); with
#       OPEN_BADGER_IMAGE_TAG=sim the simulation image, which builds on the local open-badger:groot image.
#   tools/aws/bootstrap.sh ec2-notes
#       Print setup notes for running ./container.sh on a bare EC2 GPU instance.
#
# Not covered here (create them in the console/CLI): the S3 bucket, the SageMaker IAM role,
# and the service quota "ml.g6e.2xlarge for training job usage". Put the resulting values
# in configs/launch/sagemaker.yaml.

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_TAG="${OPEN_BADGER_IMAGE_TAG:-dev}"

run() {
    echo "+ $*" >&2
    "$@"
}

ecr_push() {
    : "${AWS_REGION:?Set AWS_REGION}"
    : "${ECR_REPO:?Set ECR_REPO (repository name)}"
    local account registry uri
    account="$(aws sts get-caller-identity --query Account --output text)"
    registry="$account.dkr.ecr.$AWS_REGION.amazonaws.com"
    uri="$registry/$ECR_REPO:$IMAGE_TAG"

    aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1 \
        || run aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION"
    aws ecr get-login-password --region "$AWS_REGION" \
        | run docker login --username AWS --password-stdin "$registry"
    build_flags=()
    [[ "$IMAGE_TAG" == "groot" ]] && build_flags=(--groot)
    [[ "$IMAGE_TAG" == "sim" ]] && build_flags=(--sim)
    OPEN_BADGER_IMAGE="open-badger:$IMAGE_TAG" run "$ROOT_DIR/container.sh" build "${build_flags[@]}"
    run docker tag "open-badger:$IMAGE_TAG" "$uri"
    run docker push "$uri"
    echo "Set image_uri: $uri in configs/launch/sagemaker.yaml"
}

ec2_notes() {
    cat <<'NOTES'
EC2 GPU instance (for example g6e.xlarge, one L40S):
  - Use an AMI with the NVIDIA driver and Docker + NVIDIA Container Toolkit
    (for example an AWS Deep Learning Base GPU AMI).
  - Clone the repo, run ./container.sh build, then launch jobs with ./container.sh run.
  - Without the legacy nvidia runtime:  export OPEN_BADGER_GPU_FLAGS="--gpus all"
  - Non-interactive (ssh/nohup/cron) launches work; a TTY is only allocated when attached.
  - Export WANDB_API_KEY (and HF_TOKEN if needed) before running; container.sh passes them in.
  - For a restartable job use a stable id: export OPEN_BADGER_RUN_ID=my-run and pass
    --resume-from auto so W&B continues one run and training resumes from outputs/checkpoints.
NOTES
}

case "${1:-}" in
    ecr-push) ecr_push ;;
    ec2-notes) ec2_notes ;;
    *) echo "Usage: $0 {ecr-push|ec2-notes}" >&2; exit 2 ;;
esac
