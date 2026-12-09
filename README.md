# Open Badger

Open Badger is an early-stage framework for training and running robot policies.
The long-term goal is to support multiple model families, including VLA policies,
diffusion policies, ACT, and future world-model and specialized VLM workflows.
There are two active tracks: supervised fine-tuning of MolmoAct2 (the VLA path) and
RECAP-style value critics over frozen V-JEPA latents (the critic path, currently the
more developed one).

## Where to look

| You want | Go to |
|---|---|
| Status, results and open questions of the value critics | [docs/critics.md](docs/critics.md) |
| Return conventions, models, configs, data pipeline, run and evaluation commands, metric glossary, gotchas | [docs/critics.md](docs/critics.md) |
| Running the dataset-size and task-diversity critic sweeps | [docs/critics.md](docs/critics.md#13-scaling-sweeps) |
| Pairwise V-JEPA latent distance analysis of successful versus failed trajectories | [docs/latent_analysis.md](docs/latent_analysis.md) |
| Token-level, robot-state and joint outcome divergence (six tasks run) | [docs/latent_analysis.md](docs/latent_analysis.md#token-level-robot-state-and-joint-divergence) |
| Robot data collection (YAM) | [docs/collection.md](docs/collection.md) |
| MolmoAct2 SFT, container, cloud jobs | this README |

## Current status

- **Value critics.** The 17-task RoboCasa dataset (4,852 episodes) is converted, split and
  cached as V-JEPA 2.1 latents at 256 px. Trained so far: a predictive distributional Q
  critic (reference run: return MAE 314.58 at failure penalty 1200), a factorized critic
  (duration head plus failure head) and a Q critic at failure penalty 600. Not yet done:
  choosing the failure penalty, computing advantages on a real checkpoint, policy
  fine-tuning with them. See [docs/critics.md](docs/critics.md).
- **MolmoAct2 SFT.** The items below describe this path.

- Training reads the official `LeRobotDataset` directly. Action chunks and
  optional observation history come from LeRobot's native `delta_timestamps`
  temporal queries, configured by `data.sampling`. Windows never cross episode
  boundaries: out-of-episode steps are clamped to the episode edge and flagged
  in `<key>_is_pad`, so every frame (including terminal frames) is a sample.
- Batches come from a standard PyTorch `DataLoader` with a global, seeded
  per-epoch shuffle over all frames and any number of workers.
- The MolmoAct2 adapter uses LeRobot's official preprocessing pipeline for
  normalization, camera/text input preparation, and action formatting.
- `scripts/train.py` composes the job, model, and data YAML configs. It supports
  a one-batch VLA forward/loss check (`--vla-smoke-test`) and a one-batch
  action-prediction check (`--vla-inference-smoke-test`). The previous
  `--smoke-test` and `--inference-smoke-test` names remain accepted aliases.
- `./container.sh` builds and runs the CUDA development image and keeps the
  Hugging Face cache in the repository-mounted `.cache/huggingface` directory.

The real-checkpoint, real-dataset smoke tests are intended to validate the
integration on a GPU. Automated tests currently cover the data, preprocessing,
and orchestration contracts with test fixtures.

## Quick start

Build the development image on a host with Docker and NVIDIA Container Toolkit:

```bash
./container.sh build
```

For an ARM64 image (for example, to build for Jetson Thor from an x86 host), set
the target platform and use a separate image tag:

```bash
OPEN_BADGER_PLATFORM=linux/arm64 \
OPEN_BADGER_IMAGE=open-badger:thor \
  ./container.sh build
```

Cross-building on x86 requires ARM64 build emulation; building directly on the
target avoids emulation. Package installers select ARM64 wheels when available,
but a dependency without an ARM64 wheel may still fail to install or need a
source build. This selects the image architecture; it does not by itself
guarantee JetPack/CUDA compatibility.

For a small local test, download one dataset directory from the LeRobot community
collection:

```bash
hf download lerobot/community_dataset_v3 \
  --repo-type dataset \
  --local-dir datasets/community_dataset_v3 \
  --include '00ri/so100_test/**'
```

Prepare the local dataset by adding missing state/action quantile statistics
without uploading or modifying the Hugging Face source:

```bash
./container.sh run python3 scripts/prepare_dataset.py \
  --backend local \
  --dataset-id local \
  --data-root /workspace/open-badger/datasets/community_dataset_v3/00ri/so100_test
```

Then run an action-prediction smoke test:

```bash
./container.sh run python3 scripts/train.py \
  --backend local \
  --dataset-id local \
  --data-root /workspace/open-badger/datasets/community_dataset_v3/00ri/so100_test \
  --episodes 0 \
  --image-keys observation.images.top \
  --normalize-gripper \
  --batch-size 1 \
  --num-workers 1 \
  --vla-inference-smoke-test
```

The first run downloads the MolmoAct2 checkpoint. Subsequent container runs
reuse the Hugging Face cache. Use `--vla-smoke-test` instead to run the
supervised forward pass and loss calculation without backward or optimizer
updates.

## Training metrics and dataset passes

The training loop logs `train/loss`, scalar model metrics, and optimizer-step
duration to the console every `training.logging.every_steps` updates. TensorBoard
and Weights & Biases are optional and disabled by default. Enable either from
the CLI:

```bash
--tensorboard
--wandb
```

TensorBoard events are written under `outputs/tensorboard/<run-name>` by
default; override the location with `--tensorboard-dir`. To view them, run:

```bash
./container.sh run tensorboard \
  --logdir /workspace/open-badger/outputs/tensorboard \
  --bind_all
```

For W&B online logging, export `WANDB_API_KEY` on the host before running the
container. The wrapper forwards it (and `WANDB_MODE`, `WANDB_PROJECT`, `WANDB_ENTITY`,
`HF_TOKEN`, `OPEN_BADGER_*`) without writing secrets to the repository. Config values
left null defer to those environment variables. Use `--wandb-mode offline` to save a
local run under `outputs/wandb` and upload it later with `wandb sync`.

A stable run id (`--wandb-run-id` or `OPEN_BADGER_RUN_ID`) makes a restarted job
continue the same W&B run; combine it with `--resume-from auto` (resume if a
checkpoint exists, otherwise start fresh). If W&B cannot start, training warns and
falls back to offline mode, then to no W&B, instead of failing the job. Launcher
metadata (`OPEN_BADGER_LAUNCHER`, instance type, image tag, git SHA) is recorded in the
W&B config.

Validation metrics are filed so the headline losses stand alone: `val/` holds only the
combined `loss_total` and the individual losses, other pooled metrics go to `val_metrics/`,
and per-group metrics to `val_groups/<group>/`. Training metrics are under `train/`.

`--max-updates` (also available as `--max-steps`) is the target number of
training updates; the loader starts a new, reshuffled epoch whenever the
dataset is exhausted. One epoch is `ceil(frames / batch_size)` batches; for
`00ri/so100_test` episode 0 (573 frames), batch size 1, and gradient
accumulation 1, `--max-updates 573` is one pass. The model YAML's current default is 50,000 updates, so
set the update limit explicitly for a bounded end-to-end training trial.

Training saves a checkpoint every `training.checkpointing.save_every_steps`
training updates and at the end of the run. By default, checkpoints are written under
`outputs/checkpoints/<model>/<dataset>/<strategy>`; `--checkpoint-dir` overrides
the root. Full fine-tuning writes `model.safetensors`; LoRA writes
`adapter_model.safetensors` containing the trainable adapters and action expert;
action-expert-only writes `action_expert.safetensors`. Each checkpoint also
contains optimizer/RNG state for resuming and a metadata file identifying the
model strategy and dataset revision. These are Open Badger resume artifacts,
not yet a standalone PEFT deployment bundle. Only the newest
`training.checkpointing.keep_last_n` checkpoints are retained.

If `training.checkpointing.best_metric` names a validation metric (lower is better, for
example `val/expected_return_mae`), the run also writes `best/` (the best validation so far)
and `final/` (the last update) next to the rolling checkpoints. They hold weights and
metadata only, are not pruned, and cannot be resumed from.

Resume from the latest checkpoint in that run directory with
`--resume-from latest`, or pass a specific checkpoint directory. When resuming,
the update limit is still the target total, not the number of additional
training updates. Epoch `e` is shuffled with `training.seed + e`, so a resumed
run continues at exactly the next unseen batch without decoding the skipped
samples, for any worker count. The checkpoint identity records the selected
episodes, sample count, batch size, shuffle/drop-last settings, accumulation
steps, seed, and sampling config; resuming with any of them changed is rejected.

## Padded action steps

Near an episode end, `action_is_pad` marks chunk steps beyond the last frame.
The pinned LeRobot MolmoAct2 processor resets its horizon mask to all-false (it
supervises the clamped final action). Open Badger restores LeRobot's mask so
padded steps are excluded from the flow-matching loss and action-expert
attention. Set `finetuning.mask_action_horizon_padding: false` in the model
config to reproduce the upstream behavior.

## Adding per-frame supervision

RL targets (success labels, Monte Carlo returns, return bins, advantages) can be
attached with a small map-style `Dataset` wrapper around the `LeRobotDataset`
without changing retrieval. Key the targets by the item's absolute `index`
(stable under episode selection, shuffling, and worker sharding):

```python
class FrameSupervision(torch.utils.data.Dataset):
    def __init__(self, dataset, targets):  # targets: {absolute index: {name: tensor}}
        self.dataset, self.targets = dataset, targets

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        item.update(self.targets[int(item["index"])])
        return item
```

Pass the wrapper to `build_training_dataloader()`. Episode boundaries for
computing returns are in `dataset.meta.episodes` (`dataset_from_index`,
`dataset_to_index`).

## RECAP value critic (Qwen3.5-2B)

`recap_value_critic` is a Qwen3.5-2B vision-language backbone with a linear head
over 201 return classes, trained with cross-entropy on the observed return class.

1. Write per-episode outcomes (`meta/episode_outcomes.json`) from a results file:

   ```bash
   ./container.sh run python3 scripts/prepare_outcomes.py \
     --data-root datasets/molmoact2-droid-put-everything-in-box
   ```

2. Returns follow RECAP: each step costs `value.step_penalty` and a failed episode
   adds `value.failure_penalty`, so `G_t = -(steps remaining) - penalty * [failed]`.
   Returns are binned uniformly over `[-(max_episode_length + failure_penalty), 0]`
   into `value.num_bins` classes, with class 0 the best return. The settings live
   in [`configs/models/vla/qwen3.5-2b.yaml`](configs/models/vla/qwen3.5-2b.yaml) and
   are recorded in checkpoints, so keep them fixed between training and inference.
   `ReturnLabeledDataset` attaches `success`, `return` and `return_class` to each
   frame, keyed by absolute frame index.

3. Run a forward/loss check (no backward pass), then train:

   ```bash
   ./container.sh run python3 scripts/train.py \
     --config configs/training/train_value_critic.yaml --vla-smoke-test
   ./container.sh run python3 scripts/train.py \
     --config configs/training/train_value_critic.yaml --max-updates 1000
   ```

Robot state and the action chunk are written into the prompt as text (quantized to
`input.num_levels` integers over the dataset's q01..q99; padded steps at episode ends
read `pad`), so the backbone attends over them jointly with the images. With
`input.use_actions: true` (the default) the critic is a Monte Carlo action-value
function `Q(o, a)` of the behavior policy over the `data.sampling.action_horizon`
actions starting at each frame; this is not Q-learning, since returns are never
bootstrapped. Set `input.use_actions: false` and `action_horizon: 0` for the
state-only value `V(o)`; `input.use_state` toggles the state. Both modes need q01/q99
statistics (`scripts/prepare_dataset.py`).

Strategies (`finetuning.strategies` in the model config):
- `lora` (default): LoRA adapters on the language model's linear layers, with the
  vision tower and the vision-to-language projector completely frozen, and a fully
  trained value head. Adapters and the head stay fp32; checkpoints hold only those
  tensors (`lora.safetensors`), so they are small.
- `full_finetune`: every weight trains, vision tower included.
- `head_only`: the backbone is frozen and only the value head trains.

Validation: `validation` in `configs/data/value_critic.yaml` holds out whole episodes
(by default 2 successes and 3 failures, drawn with a fixed seed so both outcomes are
validated). They are removed from training, recorded in the config and the checkpoint
identity, and evaluated every `training.validation.every_steps` updates (every
`frame_stride`-th frame). Metrics are logged per group (`val/success/*`,
`val/failure/*`) and pooled (`val/*`); the pooled number is dominated by failures, so
read the groups. `pred_success_mass` is the probability the critic puts on return
classes better than the failure penalty (success-only), to compare with
`true_success_rate`, a calibration check against the data's success rate. Set both
counts to 0 to train on every episode, for example for the final run.

Training is single-GPU. The critic data config uses a global batch of 32, and
`train/data_wait_seconds` shows how long each update waited on the DataLoader. Camera
frames and the task text are formatted with Qwen3.5's chat template and processor
inside the critic's `preprocess_batch`; `input.image_size` controls the resize.

## Predictive V-JEPA critics

Critics that read cached frozen V-JEPA 2.1 latents instead of pixels: a distributional Q
critic (`vjepa_predictive_q_critic`) and a factorized variant that predicts steps remaining
and failure probability separately (`vjepa_factorized_critic`). Training needs the latent
cache first; the whole path is:

```bash
./container.sh run python3 scripts/convert_robocasa.py --source datasets/robocasa/pretrain_atomic --output datasets/robocasa-atomic-17
./container.sh run python3 scripts/prepare_critic_split.py --root datasets/robocasa-atomic-17
./container.sh run python3 scripts/cache_vjepa_latents.py --config configs/training/train_vjepa_predictive_critic.yaml
./container.sh run python3 scripts/train.py --config configs/training/train_vjepa_factorized_critic.yaml \
  --checkpoint-dir outputs/checkpoints/my-run --wandb --wandb-run-name my-run
./container.sh run python3 scripts/evaluate_factorized_critic.py --config configs/training/train_vjepa_factorized_critic.yaml \
  --checkpoint outputs/checkpoints/my-run/vjepa_factorized_critic/local/full_finetune/best --split test
```

Always give each run its own `--checkpoint-dir`; the default path is shared by runs of the
same model. The jobs, the return convention, evaluation outputs, the metric glossary and the
known pitfalls are in [docs/critics.md](docs/critics.md).

## MolmoAct2 fine-tuning strategies

`--strategy lora` versus `--strategy full_finetune` selects the VLM/backbone
fine-tuning method. Independently, `--action-expert-only` restricts training to
the action expert, regardless of the selected method. Without that modifier:

- `lora` trains LoRA adapters on transformer and vision-backbone target layers,
  plus the action expert.
- `full_finetune` trains the model parameters, including the vision backbone.
  The current `freeze_embedding: true` setting keeps input embeddings frozen.

Use `--gradient-checkpointing` or `--no-gradient-checkpointing` to override the
selected method's configured activation-checkpointing setting for a run.

There is not currently a "train all except the vision encoder" option. LeRobot's
LoRA optimizer groups previously supplied hard-coded rates for some groups;
its `vlm_params` bucket is the language transformer, not the vision encoder.
Open Badger keeps those groups distinct and applies
`language_learning_rate`, `vision_learning_rate`, `connector_learning_rate`,
and `action_expert_learning_rate` to the corresponding parameters.

## Configuration

- [`configs/training/train.yaml`](configs/training/train.yaml) selects the model,
  fine-tuning strategy, data config, and shared experiment-logging defaults.
- [`configs/models/vla/molmoact2.yaml`](configs/models/vla/molmoact2.yaml)
  contains the checkpoint, runtime, action limits, and training settings.
- [`configs/data/data_reader.yaml`](configs/data/data_reader.yaml) contains the
  dataset source/episode selection, cameras, normalization, temporal sampling
  (action horizon/spacing, observation history), and DataLoader settings.

Critic model configs live in
[`configs/models/critics/`](configs/models/critics/) (V-JEPA 2.1 and DINOv2; they are not
VLAs). A model file can define named `variants`; a job picks one with `model.variant` and
may deep-merge changes on top with `model.overrides` and `data.overrides` (lists are
replaced), so jobs differ from each other by a few lines. The critic jobs are listed in
[docs/critics.md](docs/critics.md#5-configuration).

`scripts/train.py --help` lists command-line overrides, including dataset root,
episodes, camera keys, gripper normalization, batch size, and worker count.

## Cloud jobs

`scripts/cloud_jobs.py` is a dry run by default: it prints what it would do and makes
no AWS calls unless you pass `--submit` (which costs money).

1. Push the image: `AWS_REGION=... ECR_REPO=open-badger tools/aws/bootstrap.sh ecr-push`.
2. Fill in `configs/launch/sagemaker.yaml` (region, role, image URI, bucket; the
   default instance is `ml.g6e.xlarge`, one 48 GB L40S, with managed spot training).
3. Stage the dataset: `./container.sh run python3 scripts/cloud_jobs.py stage-data --dataset-dir
   datasets/<name> --s3-uri s3://<bucket>/<prefix>/<name> --submit`.
4. `export WANDB_API_KEY=...`, preview with `./container.sh run python3 scripts/cloud_jobs.py sagemaker --
   --max-updates 500`, then add `--submit`.

The project code is shipped as an S3 tarball and unpacked over the image at job start,
so code changes do not need an image rebuild. Checkpoints sync to S3 and a restarted
spot job resumes from them. Each full fine-tune checkpoint is large (model plus
optimizer state), so raise `training.checkpointing.save_every_steps` and lower
`keep_last_n` for cloud runs. SageMaker environment variables, including
`WANDB_API_KEY`, are visible in the SageMaker console. For EC2, run `./container.sh`
directly (`tools/aws/bootstrap.sh ec2-notes`). CHTC submission is not implemented; a
CHTC job must set `OPEN_BADGER_LAUNCHER=chtc` and `OPEN_BADGER_RUN_ID`, and use
`WANDB_MODE=offline` with `wandb sync` when compute nodes have no internet.

## Current limitations

- One LeRobot dataset is opened per run; combining datasets is not implemented. (The critic
  path merges the 17 RoboCasa tasks into a single converted dataset beforehand.)
- Local and Hugging Face sources are supported by the current entry point. The
  SageMaker launcher is tested only with fake AWS clients and has not been run against a
  real account; CHTC launching is not implemented.
- The learning rate is constant unless `finetuning.scheduler.type: cosine` is set
  (linear warmup, then cosine decay to `decay_learning_rate`, applied to every
  parameter group; the value critic config enables it). Hold-out validation is
  available where a data config defines `validation` (the value critic's does).
  There is no distributed-training path. `training.mixed_precision` is not
  consumed; `runtime.dtype` sets the model dtype, but the loop does not add an AMP
  autocast/scaler context.
- `runtime.backend`, `runtime.requires_grad`, and the `optimization` block are
  placeholders and do not affect execution. Trainable parameters are selected
  by the model's fine-tuning strategy.
- Observation history (`data.sampling.observation_history_steps > 1`) is
  retrieved by the loader, but the pinned MolmoAct2 policy consumes a single
  frame, so MolmoAct2 rejects history greater than one.

## Repository layout

```text
configs/
├── models/vla/          MolmoAct2, Qwen3.5 and other VLA configs (act.yaml and diffusion_policies/ sit beside it)
├── models/critics/      V-JEPA 2.1 (with variants) and DINOv2 critic configs
├── data/                Dataset, sampling and DataLoader settings
├── training/            One YAML per job
├── sweeps/              Sequential experiment sweeps (scripts/run_sweep.py)
├── analysis/            Latent distance and token divergence configs (scripts/analyze_latent_distances.py, analyze_token_divergence.py)
├── launch/              Cloud launch settings
└── collection/, distributed/   Data collection and (unused) distributed settings
scripts/                 Train, dataset preparation, latent caching, critic evaluation, cloud jobs
src/open_badger/
├── analysis/            Latent distance, token, robot-state and temporal divergence statistics and plots
├── data/                LeRobotDataset opening, return labels (returns.py), latent cache and anchor dataset (latents.py), source_filter provenance (provenance.py)
├── inference/           Inference scaffolding
├── logging/             Logging scaffolding
├── models/              Registry, MolmoAct2 adapter, value critics, predictive and factorized V-JEPA critics
└── training/            DataLoader composition, training loop, checkpointing, critic evaluation math
tests/                   Data, model, training and evaluation contract tests (CPU)
docs/                    critics.md (critic status and runbook), latent_analysis.md, collection.md
tools/docker/            CUDA development container
```

## Data collection

The pinned `Msuri27/yam-abc-reproduce` fork provides single-arm leader/follower
recording, a collection GUI, camera discovery, and LeRobot v3 conversion through
`scripts/collect.py`. It uses a separate Python environment from training.
See [collection setup and commands](docs/collection.md), including single-arm hardware recording
and the current limits on drivetrain/spine capture.
