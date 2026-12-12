# 00 Environment: Docker images and AWS

The code runs in three Docker images. They share the repository but differ in their Python stack, so no single image
can run every step.

| Image | Dockerfile | Used for | Runs |
|---|---|---|---|
| `open-badger:dev` | [Dockerfile](../../tools/docker/Dockerfile) | data preparation, the V-JEPA latent encoder, critic training and evaluation, divergence analysis, advantage labels | locally on your GPU |
| `open-badger:groot` | [Dockerfile.groot](../../tools/docker/Dockerfile.groot) | GR00T N1.5 post-training (pinned Isaac-GR00T fork, torch 2.5.1, flash-attn) | SageMaker |
| `open-badger:sim` | [Dockerfile.sim](../../tools/docker/Dockerfile.sim) | RoboCasa 1.0.0, robosuite 1.5.2, MuJoCo 3.3.1 with EGL; policy rollouts. Builds on `open-badger:groot` | SageMaker |

Requirements: Docker with the NVIDIA Container Toolkit, an NVIDIA GPU for steps 1b to 5 (16 GB is enough), about 300 GB
of free disk for the data and the latent cache, and for steps 6 and 7 an AWS account with SageMaker and ECR access.

## Build

From the repository root. `container.sh` is a thin wrapper around `docker build`.

```bash
./container.sh build            # open-badger:dev
./container.sh build --groot    # open-badger:groot (compiles flash-attn, which takes a while)
./container.sh build --sim      # open-badger:sim, FROM open-badger:groot, so build groot first
```

The sim build downloads the RoboCasa kitchen assets from Hugging Face at pinned revisions and fails if the simulator or
the GR00T policy do not import with the pinned versions.

## Run commands in an image

Every later README runs commands as `badger <command>`. Define one prefix per image in your shell:

```bash
RUN="docker run --rm --runtime=nvidia --shm-size=4g -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY -e HF_TOKEN"
BADGER="$RUN open-badger:dev badger"         # critic image
BADGER_SIM="$RUN open-badger:sim badger"     # simulation image, only to run steps 6 and 7 without SageMaker
```

- `--shm-size=4g` is needed by the data-loader workers. On a host without the legacy `nvidia` runtime use
  `--gpus all` instead of `--runtime=nvidia`.
- Files written by a container are owned by root. Read them from the host, or `sudo chown -R $USER outputs datasets`.
- `./container.sh run badger <command>` does the same with an interactive shell, camera devices and your AWS
  credentials mounted. It does not set `--shm-size`.
- `WANDB_API_KEY` enables `--wandb` logging; everything also runs without it.

## AWS setup (steps 6 and 7 only)

Steps 6 and 7 run as SageMaker training jobs. Create once, in one region (the configs use `us-east-1`):

1. **An S3 bucket** for datasets, checkpoints and results.
2. **A SageMaker execution role** with S3 and ECR read/write access.
3. **Service quota** "ml.g6e.2xlarge for training job usage" (one L40S). The 4-GPU variant of the GR00T job also needs
   "ml.g6e.12xlarge".
4. **Credentials on the host**: `aws login` (or any AWS CLI login).

Then put your three account values in [configs/launch/sagemaker.yaml](../../configs/launch/sagemaker.yaml), the master
that every launch file extends:

```yaml
role_arn: arn:aws:iam::<account-id>:role/<your-sagemaker-role>
image_uri: <account-id>.dkr.ecr.<region>.amazonaws.com/open-badger:dev   # groot.yaml and sim.yaml override the tag
s3:
  bucket: <your-bucket>
```

and the account id in the `image_uri` of [groot.yaml](../../configs/launch/groot.yaml) and
[sim.yaml](../../configs/launch/sim.yaml). The policy checkpoint locations in
[configs/evaluation/sim.yaml](../../configs/evaluation/sim.yaml) are edited in step 7.

### Push the GR00T and simulation images to ECR

```bash
AWS_REGION=us-east-1 ECR_REPO=open-badger OPEN_BADGER_IMAGE_TAG=groot tools/aws/bootstrap.sh ecr-push
AWS_REGION=us-east-1 ECR_REPO=open-badger OPEN_BADGER_IMAGE_TAG=sim   tools/aws/bootstrap.sh ecr-push
```

Each command creates the repository if needed, builds the image (`groot` before `sim`), tags it and pushes it. Code
changes do not need a new push: every job uploads `src/` and `configs/` of your checkout as a tarball that replaces the
code in the image.

### Submitting jobs

`badger cloud ...` is a dry run that prints the SageMaker request and makes no AWS call. Add `--submit` to launch
(this costs money) and `--follow` to stream the log. Run it inside the dev image with short-lived credentials:

```bash
tools/aws/run.sh badger cloud groot --config configs/launch/groot_1gpu.yaml --job-name groot-run-1 --submit --follow
```

`tools/aws/run.sh` exports your current AWS login into one container run. A job that is still running when you detach
(Ctrl-C) keeps running; reattach with `tools/aws/run.sh badger cloud follow <job-name>`.
