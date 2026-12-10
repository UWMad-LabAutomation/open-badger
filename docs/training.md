# Training

`scripts/train.py` (`open_badger.training.run.main`) trains every model from a job config. `--help` lists the
command-line overrides: dataset root, episodes, camera keys, gripper normalization, batch size, workers, update
limit, logging and resuming.

## Configs

A job in `configs/training/` names a model file, a data file and a fine-tuning strategy:

| Job | What it is |
|---|---|
| `vla/molmoact2.yaml` | MolmoAct2 supervised fine-tuning (`configs/data/data_reader.yaml`) |
| `critics/recap/qwen3.5-2b.yaml` | RECAP critic on Qwen3.5-2B |
| `critics/image/dinov2.yaml`, `critics/image/vjepa2.yaml` | Pooled single-frame image critics |
| `critics/latent/q_critic.yaml` | Reference 17-task Q critic: penalty 1200, support [-2400, 0], batch 32, validation every 500. Keep it unchanged for reproducibility. |
| `critics/latent/factorized.yaml` | Factorized critic, action conditioned. Support [0, 1050] steps, batch 64 x 2, best snapshot by validation return MAE at C=1200 |
| `critics/latent/state_value.yaml` | The final action-free `V(s)` critic, plain loss ([experiments](experiments.md#final-state-value-critic)) |
| `critics/latent/experiments/q_critic_penalty600.yaml` | Q critic at penalty 600, support [-1650, 0], batch 64 x 2, schedule scaled to the larger batch |
| `critics/latent/experiments/q_critic_droid.yaml` | Q critic on the 40-episode DROID set (384 px cache, one task) |
| `critics/latent/experiments/factorized_state_only.yaml` | The factorized critic with `use_actions: false` |
| `critics/latent/experiments/state_value_divergence_weighted.yaml` | `V(s)` with the onset-ramp loss weighting |

Composition (`open_badger.config.load_training_config`):

- `model.variant`: a model file may hold shared settings plus named `variants`. `vjepa2.1-vitb.yaml` has
  `value_critic` (the pooled image critic) and `predictive` (the latent critics).
- `model.overrides` and `data.overrides` are deep-merged on top of the model and data files. Lists are replaced, not
  merged. This lets one variant serve several jobs, which differ by a few lines.
- Relative `config:` paths are resolved from the job file.

Settings shared by the RoboCasa latent critics (`configs/data/robocasa_predictive_critic.yaml` and
`vjepa2.1-vitb.yaml`):

- 256 px, cameras `robot0_agentview_left/right` and `robot0_eye_in_hand`.
- Anchor stride 16, history of 4 frames at 0.2 s, 16 actions.
- AdamW, lr 3e-4, betas 0.9/0.95, weight decay 0.01, gradient clip 1.0, cosine schedule, 5 epochs.

### Source filter

`data.source_filter` (`sources: [rollout]`, `policy_prefixes: [gr00t]`) keeps human demonstrations out of the critic
data. Training, the sweep runner and the analyses drop non-matching episodes from train, validation and test
(`open_badger.data.excluded_episodes`).

- Remaining episodes keep their split assignment. `meta/critic_split.json` is not rewritten, and its q01/q99
  statistics still include humans.
- A missing or unknown `source` or `policy` raises an error instead of being guessed.
- `--all-sources`, or deleting the key, trains on every source. Checkpoints from before the filter (including
  `A_100`) saw human demonstrations.

## Data preparation

A LeRobot dataset from Hugging Face or disk. This adds missing state and action quantile statistics without
modifying the source:

```bash
./container.sh run python3 scripts/prepare_dataset.py --backend local --dataset-id local --data-root <dir>
./container.sh run python3 scripts/prepare_outcomes.py --data-root <dir>    # meta/episode_outcomes.json from results.json
```

RoboCasa, 17 tasks, from the `pretrain_atomic` release (one `<Task>/lerobot` directory per task, LeRobot v2.1):

```bash
# convert to v3.0, merge, write outcomes (CPU; output is root-owned when written from docker)
./container.sh run python3 scripts/convert_robocasa.py --source datasets/robocasa/pretrain_atomic --output datasets/robocasa-atomic-17
# fixed test split and train-only q01/q99 (refuses to overwrite without --force)
./container.sh run python3 scripts/prepare_critic_split.py --root datasets/robocasa-atomic-17
# latent cache (GPU, about 255 GB at 256 px)
./container.sh run python3 scripts/cache_vjepa_latents.py --config configs/training/critics/latent/q_critic.yaml
```

About the data:

- **Size.** 4,852 episodes and 2,456,658 frames, human demonstrations plus GR00T rollouts. 1,449 episodes fail,
  all of them rollouts (29.9%). The longest labeled episode is 1,050 frames.
- **Test split.** 444 episodes (10%, seed 0, stratified by task, source and outcome), stored in
  `meta/critic_split.json` with the train-only statistics. Never change it after a run has used it.
- **Validation.** The dataset's own `valid` split (485 episodes), grouped as `<task>/<outcome>`, or
  `<task>/<source>/<outcome>` when sources are mixed.
- **Anchors.** One per 16 frames of the labeled part: 93,547 train, 11,482 validation and 10,732 test.
- **Cache.** BF16 latents `[3 cameras, 512 tokens, 768]` per clip, in `datasets/robocasa-atomic-17-vjepa256`.
  `LatentCache.check` compares cameras, history, anchor stride and horizon, but **not** image size. A size mismatch
  shows up as a shape error on the first batch.
- Regenerate the cache only when the encoder input changes (image size, cameras, history, stride, horizon).
  Everything else reads from it.

Windows of the MolmoAct2 path never cross episode boundaries. Out-of-episode steps are clamped to the episode edge
and flagged in `<key>_is_pad`. Batches come from a standard `DataLoader` with a seeded per-epoch shuffle over all
frames.

## Running

```bash
docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY \
  open-badger:dev scripts/train.py --config configs/training/critics/latent/factorized.yaml \
  --checkpoint-dir outputs/checkpoints/my-run --wandb --wandb-run-name my-run
```

- **Use a unique `--checkpoint-dir` for every run.** The default path,
  `outputs/checkpoints/<model>/<dataset>/<strategy>`, is shared by runs of the same model.
- Data loader workers pass whole batches through shared memory. Batch 64 with both clips is about 0.3 GB, so 4
  workers need `--shm-size` of at least 4g.
- Smoke tests: `--vla-smoke-test` runs a one-batch forward and loss. `--vla-inference-smoke-test` runs a one-batch
  action prediction. The old names `--smoke-test` and `--inference-smoke-test` are still accepted.
- `scripts/audit_model.py` (same arguments) prints trainable parameters, precision, optimizer groups and model
  inputs before a run, without a forward pass.

### Updates, checkpoints and resuming

- `--max-updates` (alias `--max-steps`) is the target number of optimizer updates. `--epochs`, or `training.epochs`
  in the config, converts epochs to updates. One epoch is `ceil(frames / batch_size)` batches; the loader reshuffles
  at each epoch boundary.
- **Rolling checkpoints.** A checkpoint is saved every `training.checkpointing.save_every_steps` updates and at the
  end, and the newest `keep_last_n` are kept. Each holds the trainable weights, the optimizer and RNG state, and
  metadata with the run identity.
- **Best snapshots.** `training.checkpointing.best_metric` names a validation metric, lower is better. The run then
  also writes `best/` and `final/`. Further snapshots can follow other metrics (the state-value critic keeps
  `best_autonomous` and `best_post_divergence`). Snapshots hold weights and metadata only. They are never pruned
  and cannot be resumed from.
- **Resuming.** `--resume-from latest`, `auto` (resume if a checkpoint exists) or a checkpoint directory.
  - The update limit stays the target total.
  - Epoch `e` is shuffled with `training.seed + e`, so a resumed run continues at exactly the next unseen batch.
  - The identity covers the selected episodes, sample count, batch size, shuffle settings, accumulation steps,
    seed, sampling config and the `value` block. Changing any of them blocks the resume, even an
    evaluation-only change to `failure_penalty`.
- **Run manifest.** `run_manifest.json` is written next to the checkpoints before training starts
  (`training/manifest.py`). It records:
  - the resolved model and data configs, and the return config;
  - parameter counts (total, trainable, per module) and the normalization statistics;
  - the training and validation episode ids, with counts by task, source and outcome, and the anchor counts;
  - the test episodes;
  - the Python and torch versions, the device and the command line;
  - the code revision: commit, dirty flag, diff hash and changed paths.

### Metrics and logging

The console logs `train/loss`, the model's scalar metrics and the step time every
`training.logging.every_steps` updates. TensorBoard (`--tensorboard`, written to `outputs/tensorboard/<run>`) and
W&B (`--wandb`) are optional.

- `--wandb-mode offline` saves the run under `outputs/wandb` for a later `wandb sync`.
- A stable `--wandb-run-id` (or `OPEN_BADGER_RUN_ID`) with `--resume-from auto` continues the same W&B run.
- If W&B cannot start, training falls back to offline mode and then to no W&B, instead of failing the job.

Validation metrics are filed so that the headline losses stand alone:

- `val/` holds only `loss_total` and the individual losses.
- Other pooled metrics are under `val_metrics/`.
- Per-group metrics are under `val_groups/<group>/`.
- Pooled autonomous and human metrics are under `val_autonomous/` and `val_human/`.
- `train/loss` and `val/loss_total` are the same objective.

| Metric | Meaning |
|---|---|
| `loss_q` | Cross-entropy of the return distribution |
| `loss_duration`, `loss_outcome` | Duration cross-entropy and failure BCE (factorized) |
| `loss_pred`, `loss_pred_weighted` | Future-latent L1, and the same multiplied by its weight |
| `loss_total` | The full training objective, evaluated with dropout off |
| `accuracy` | Exact match of the argmax bin |
| `mean_abs_bin_error`, `expected_abs_bin_error` | Bin distance of the argmax bin and of the expected bin |
| `expected_return_mae` | Mean absolute error of the expected return. For the factorized critic it is reconstructed at the default `C`. |
| `normalized_return_mae`, `support_normalized_return_mae` | MAE divided by the mean absolute true return, or by the width of the return support |
| `pred_success_mass`, `true_success_rate` | Probability mass above `-failure_penalty`, and the actual success rate |
| `expected_duration_mae` | Duration error in steps (factorized) |
| `outcome_accuracy`, `brier`, `mean_pred_failure_prob`, `actual_failure_rate` | Failure head quality and calibration (factorized) |
| `<phase>_<metric>` | Metric over the pre, transition or post-divergence anchors (critics with onsets) |
| `grad_qp_*`, `grad_norm_*`, `grad_cos_*`, `grad_ratio_*` | Gradient diagnostics between objectives, global and per block |

Pooled validation metrics are batch-size-weighted means of per-batch values. AUROC, per-stage and per-task
discrimination therefore come only from the evaluation scripts.

### Per-frame supervision

Targets such as success labels, returns or advantages can be attached with a map-style `Dataset` wrapper keyed by
the item's absolute `index`. The index is stable under episode selection, shuffling and worker sharding.
`ReturnLabeledDataset` and `LatentWindowDataset` do this. Episode boundaries are in `dataset.meta.episodes`.

## Evaluation

The evaluation scripts run on the GPU, against a checkpoint directory, on `--split valid` or `--split test`
(`open_badger.evaluation`):

```bash
scripts/evaluate_value_critic.py --config <job.yaml> --checkpoint <dir>/best --split valid
scripts/evaluate_factorized_critic.py --config <job.yaml> --checkpoint <dir>/best --split test --wandb
scripts/evaluate_action_sensitivity.py --config <job.yaml> --checkpoint <dir>/best --split test --wandb
```

- **`value`.** Unweighted scores per task, timestep, source, outcome and divergence phase, plus the gap between
  train and held-out.
- **`factorized`.** Duration, failure, a failure-penalty sweep and advantages. Advantages run only when a
  state-value source is given: `--state-critic-config` with `--state-critic-checkpoint`, and/or
  `--marginal-samples N`.
- **`sensitivity`.** How much the outputs move when only the actions are swapped for recorded chunks of other
  episodes of the same task.
- Reports are JSON files in the checkpoint folder. A later `best/` snapshot replaces that folder, so pass
  `--output` while training is still running.

## Sweeps

`scripts/run_sweep.py` (`training/sweep_runner.py`) runs the experiments of `configs/sweeps/critic_scaling.yaml` one
after another, each in its own `scripts/train.py` process. All of them use:

- the Q critic at failure penalty 1050, support [-2100, 0] in 201 bins;
- batch 64 x 2, learning rate 3e-4, prediction weight 10, five epochs;
- the 256 px cache and seed 42.

The config's `require` block fails planning if a composed job drifts from that.

- **Sweep A (`A_6p25` to `A_100`).** Nested subsets of the training pool over all 17 tasks, stratified by task and
  outcome. Validation is the full validation split.
- **Sweep B (`B_t03` to `B_t17`).** 3, 6, 9, 12 and 17 nested tasks, with the same 690 training episodes split
  equally over the tasks. The core tasks `CoffeeSetupMug`, `PickPlaceCounterToCabinet` and `TurnOnMicrowave` are
  always included, and validation uses only their episodes.
- The test split is never in any list, and planning checks that train, validation and test are disjoint.
- Each experiment writes `job.yaml`, `train.log`, `status.json` and `checkpoints/` under
  `outputs/sweeps/critic_scaling/<id>/`, and its manifest under `manifests/<id>.json`.
- `results.csv` and `results.json` are rebuilt after every experiment. They hold the best and final validation
  metrics, episode and anchor counts, updates, best step and run time. `plan_mismatches` lists any difference
  between the planned and the reported counts.

Flags:

- `--dry-run` prints the plan and launches nothing.
- `--sweep A|B|all` and `--experiment <id>` select what runs.
- `--resume` continues unfinished experiments.
- `--force` moves an experiment's earlier directory to `_superseded/` and restarts it.
- `--no-wandb` turns off W&B.

Without `--resume`, an unfinished experiment stops the launch instead of being overwritten. A failed experiment is
logged and the sweep goes on; the exit code is 1 at the end.

## Cloud jobs

`scripts/cloud_jobs.py` (`launch/jobs.py`) is a dry run unless you pass `--submit`, which costs money.

1. Push the image: `AWS_REGION=... ECR_REPO=open-badger tools/aws/bootstrap.sh ecr-push`.
2. Fill in `configs/launch/sagemaker.yaml`: region, role, image URI and bucket. The default instance is
   `ml.g6e.xlarge` (one 48 GB L40S) with managed spot training.
3. Stage the dataset: `scripts/cloud_jobs.py stage-data --dataset-dir datasets/<name> --s3-uri s3://<bucket>/<prefix> --submit`.
4. Preview with `scripts/cloud_jobs.py sagemaker -- --max-updates 500`, then add `--submit`. Follow the job with
   `scripts/cloud_jobs.py follow <job>`.

Notes:

- The code ships as an S3 tarball unpacked over the image, so code changes need no image rebuild.
- Checkpoints sync to S3, and a restarted spot job resumes from them.
- SageMaker environment variables, `WANDB_API_KEY` included, are visible in the console.
- The launcher is tested only with fake AWS clients. CHTC submission is not implemented.

## Limitations and gotchas

- One LeRobot dataset is opened per run. The 17 RoboCasa tasks are merged into one dataset beforehand.
- There is no distributed training. `training.mixed_precision`, `runtime.backend`, `runtime.requires_grad` and the
  `optimization` block are not read. `runtime.dtype` sets the model dtype.
- The learning rate is constant unless `finetuning.scheduler.type: cosine` is set: a linear warmup, then cosine
  decay to `decay_learning_rate`.
- Files written from docker are root-owned. `best/` and `final/` are created readable; for anything else, use
  docker or `chmod -R a+rX`.
