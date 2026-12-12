# Training

`badger train` (`open_badger.training.run.main`) trains every model from a job config. `--help` lists the
command-line overrides: dataset root, episodes, camera keys, gripper normalization, batch size, workers, update
limit, logging and resuming.

## Configs

A training job (`configs/experiments/critic/*.yaml`) names a model master, a data master and the overrides of one
experiment; see [configs/README.md](../configs/README.md) for the layout, the `extends` mechanism and the table of
paper experiments. Composition (`open_badger.config.load_training_config`):

- `model.config` and `data.config` are paths relative to the job file.
- `model.overrides` and `data.overrides` are deep-merged on top of the masters. Mappings merge key by key; lists are
  replaced; `null` replaces a mapping.
- `model.strategy` picks the fine-tuning strategy of the master (`full_finetune` by default).

Settings shared by the critics are in the masters: 256 px, cameras `robot0_agentview_left/right` and
`robot0_eye_in_hand`, anchor stride 16, a history of 4 frames at 0.2 s, 16 actions, AdamW, lr 3e-4, cosine schedule,
5 epochs.

### Source filter

`data.source_filter` (`sources: [rollout]`, `policy_prefixes: [gr00t]`) keeps human demonstrations out of the data. The
critic masters set it to `null` (every source); only the divergence study's job sets it. Training, the sweep runner and the
analyses drop non-matching episodes from train, validation and test (`open_badger.data.excluded_episodes`).

- Remaining episodes keep their split assignment; `meta/critic_split.json` is not rewritten.
- A missing or unknown `source` or `policy` raises an error instead of being guessed.
- `--all-sources` (on `badger evaluate value` and the analyses) ignores the filter.

## Data preparation

Conversion, splits, the VLA subset and the latent cache are step-by-step in
[experiments/01-data](../experiments/01-data/README.md). Facts the other documents rely on:

- **Size.** 4,852 episodes and 2,456,658 frames, human demonstrations plus GR00T rollouts. 1,449 episodes fail, all of
  them rollouts. The longest labeled episode is 1,050 frames.
- **Validation.** The dataset's own `valid` split (485 episodes), grouped as `<task>/<source>/<outcome>`, or `<task>`
  when `validation.group_by: task`.
- **Cache.** BF16 latents `[3 cameras, 512 tokens, 768]` per clip. `LatentCache.check` compares cameras, history,
  anchor stride and horizon, but **not** image size; a size mismatch shows up as a shape error on the first batch.
  Regenerate the cache only when the encoder input changes.
- A dataset is read through LeRobot; `meta/episode_outcomes.json` is written by `badger convert-robocasa`.

## Running

```bash
$BADGER train --config configs/experiments/critic/jepa_state_value.yaml \
  --checkpoint-dir outputs/checkpoints/jepa_state_value --wandb --wandb-run-name jepa_state_value
```

(`$BADGER` is defined in [00-environment](../experiments/00-environment/README.md).)

- **Use a unique `--checkpoint-dir` for every run.** The default path,
  `outputs/checkpoints/<model>/<dataset>/<strategy>`, is shared by runs of the same model.
- Data loader workers pass whole batches through shared memory. Batch 64 with both clips is about 0.3 GB, so 4
  workers need `--shm-size` of at least 4g.
- `badger audit` (same arguments) prints trainable parameters, precision, optimizer groups and model
  inputs before a run, without a forward pass.

### Updates, checkpoints and resuming

- `--max-updates` is the target number of optimizer updates. `--epochs`, or `training.epochs`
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
  (`training/checkpointing.py`). It records:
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
| `loss_pred`, `loss_pred_weighted` | Future-latent L1, and the same multiplied by its weight |
| `loss_total` | The full training objective, evaluated with dropout off |
| `accuracy` | Exact match of the argmax bin |
| `mean_abs_bin_error`, `expected_abs_bin_error` | Bin distance of the argmax bin and of the expected bin |
| `expected_return_mae` | Mean absolute error of the expected return |
| `normalized_return_mae`, `support_normalized_return_mae` | MAE divided by the mean absolute true return, or by the width of the return support |
| `pred_success_mass`, `true_success_rate` | Probability mass above `-failure_penalty`, and the actual success rate |
| `<phase>_<metric>` | Metric over the pre, transition or post-divergence anchors (critics with onsets) |
| `grad_qp_*`, `grad_norm_*`, `grad_cos_*`, `grad_ratio_*` | Gradient diagnostics between objectives, global and per block |

Pooled validation metrics are batch-size-weighted means of per-batch values. AUROC, per-stage and per-task
discrimination therefore come only from the evaluation commands.

### Per-frame supervision

Targets such as success labels, returns or advantages can be attached with a map-style `Dataset` wrapper keyed by
the item's absolute `index`. The index is stable under episode selection, shuffling and worker sharding.
`ReturnLabeledDataset` and `LatentWindowDataset` do this. Episode boundaries are in `dataset.meta.episodes`.

## Evaluation

`badger evaluate value` scores a checkpoint on `--split valid` or `--split test` (`open_badger.evaluation`): unweighted
cross-entropy and expected-return error per task, timestep, source, outcome and divergence phase, plus the gap between
train and held-out anchors. Reports are files in `<checkpoint>/evaluation-<split>/` (override with `--output-dir`; a later
`best/` snapshot replaces that folder, so set it while training is still running). See
[experiments/02-final-critic](../experiments/02-final-critic/README.md).

## Sweeps

`badger sweep` (`training/sweep_runner.py`) runs the experiments of `configs/experiments/critic/scaling.yaml` one
after another, each in its own `badger train` process. All of them use:

- the action-conditioned critic of `jepa_action_conditioned.yaml` at failure penalty 1050, support [-2100, 0] in 201 bins;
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
  `outputs/critic_scaling/<id>/`, and its manifest under `manifests/<id>.json`.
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

`badger cloud` (`launch/jobs.py`) is a dry run unless you pass `--submit`, which costs money. Subcommands: `stage-data`
(upload a dataset directory to S3), `groot` (GR00T post-training), `sim`
(replay gate and policy evaluation) and `follow` (stream a running job). The settings are in `configs/launch/`
([sagemaker.yaml](../configs/launch/sagemaker.yaml) is the master the others extend). The paper's cloud steps are
[06](../experiments/06-vla-post-training/README.md) and [07](../experiments/07-sim-evaluation/README.md); the images and AWS
setup are in [00-environment](../experiments/00-environment/README.md).

- The code ships as an S3 tarball unpacked over the image, so code changes need no image rebuild.
- Checkpoints sync to S3, and a restarted job resumes from them.
- SageMaker environment variables, `WANDB_API_KEY` included, are visible in the console.
- The critics are trained locally: the latent cache is not carried to SageMaker. The launcher is tested only with fake
  AWS clients.

## Limitations and gotchas

- One LeRobot dataset is opened per run. The 17 RoboCasa tasks are merged into one dataset beforehand.
- There is no distributed training. `training.mixed_precision`, `runtime.backend`, `runtime.requires_grad` and the
  `optimization` block are not read. `runtime.dtype` sets the model dtype.
- The learning rate is constant unless `finetuning.scheduler.type: cosine` is set: a linear warmup, then cosine
  decay to `decay_learning_rate`.
- Files written from docker are root-owned. `best/` and `final/` are created readable; for anything else, use
  docker or `chmod -R a+rX`.
