# Value critics: status, design and runbook

Last updated: 2026-12-09. Read this first if you are a person or an agent picking up the critic work.
The root [README](../README.md) covers the MolmoAct2 SFT path, the container and cloud tooling.

## 1. Where things stand

The goal is a RECAP-style critic: a model that scores robot states (and actions) by expected return, so
advantages can condition or filter policy fine-tuning (GR00T post-training is the intended consumer).
Policy fine-tuning has **not** been launched; the critic is still being characterized.

| Item | State |
|---|---|
| Data | RoboCasa atomic, 17 tasks, 4,852 episodes. Converted, split and V-JEPA-cached at 256 px. |
| Predictive Q critic, 17 tasks (penalty 1200) | Trained. Final validation return MAE 314.58, bucket error 26.22, exact-bin accuracy 18.02%, future-latent L1 0.42689. This is the reference run. |
| Factorized critic (duration head plus failure head) | Trained and evaluated on the test split at its best checkpoint (update 1,125 of 3,655). Return MAE at C=1200 is 336.9 (probability-weighted) and 319.9 (hard), worse than the reference. Failure AUROC 0.910. Details in section 8. |
| Predictive Q critic, penalty 600 | Trained (3,655 updates, `outputs/checkpoints/predictive-q-penalty600`). Not yet evaluated or summarized; no best-checkpoint snapshot because the job sets no `best_metric`. |
| State-only factorized critic | Configured, not trained. Needed as `V(s)` for advantages. |
| Failure-penalty selection | **Not decided.** The evaluation sweeps penalties but nothing ranks or picks one (section 7). |
| Advantage estimates | Implemented in the evaluation script, never run on a real checkpoint. |
| Action-sensitivity diagnostic | Implemented, never run on a real checkpoint. |
| Scaling sweeps (dataset size, task diversity) | Runner and config implemented and dry-run checked; not launched. See section 13. |

Open questions are in section 10.

## 2. Return conventions (do not change silently)

- Every step costs `value.step_penalty` (1.0). A failed episode adds `value.failure_penalty` at its last
  labeled frame. Undiscounted. For labeled length `T` and frame `t`:
  `G_t = -step_penalty * (T - 1 - t) - failure_penalty * [failed]`.
- The last labeled frame has zero steps remaining: return 0 for a success, `-failure_penalty` for a failure.
- A successful episode is labeled only up to its first success frame, inclusive (`first_success_frame` in
  `meta/episode_outcomes.json`). Failed episodes keep every frame.
- Returns are binned uniformly over `[-(max_episode_length * step_penalty + failure_penalty), 0]` into
  `value.num_bins` (201) classes, rounded to the nearest bin. **Class 0 is the best return.** An episode
  longer than `value.max_episode_length` is an error rather than silently clamped.
- Code: `src/open_badger/data/returns.py` (`ReturnConfig`, `episode_returns`, `returns_to_classes`,
  `classes_to_returns`, `ground_truth_return`, `reconstruct_return`, `ReturnLabeledDataset`).

## 3. Models

All three are frozen V-JEPA 2.1 ViT-B latents (cached, never encoded during training) feeding a trainable
transformer. The encoder is used only by `scripts/cache_vjepa_latents.py`.

**Predictive Q critic** (`vjepa_predictive_q_critic`, `VJEPAPredictiveQCritic`). Input per sample: 3 cameras
by 4 history frames (spaced 0.2 s) of unpooled latents, a 4-step robot-state history, a 16-step executed
action chunk and a task token. 128 learned latents plus a readout token run through 4 blocks (self-attention,
cross-attention to the projected visual tokens, SwiGLU; width 384, 6 heads). Heads:
a 201-bin return distribution (MLP, hidden 512) trained with cross-entropy, and an auxiliary decoder that
predicts the future clip's latents (L1, valid targets only). Training loss: `loss_q + predictive.loss_weight * loss_pred`
(weight 10). With `input.use_actions: false` the action tokens are dropped and the critic estimates `V(s)`.

**Factorized critic** (`vjepa_factorized_critic`, `VJEPAFactorizedCritic`). Same transformer. The Q head is
replaced by a 201-bin **duration** distribution over steps remaining (`[0, max_episode_length]`) and one
**failure** logit. Loss: `CE(duration) + value.outcome_weight * BCE(failure) + predictive.loss_weight * loss_pred`.
The failure penalty is in no target, loss or gradient. Q is reconstructed afterward:
`Q = -E[duration] - C * P(failure)` (probability-weighted, the primary estimator) or with `P >= 0.5` (hard).
`value.failure_penalty` is only the default `C` for metrics and best-checkpoint selection.

Frozen encoder note: the encoder is not aligned to the critic objective, only the trainable transformer is.

## 4. Code map

| Path | Role |
|---|---|
| `src/open_badger/data/returns.py` | Return labels and conventions (section 2) |
| `src/open_badger/data/latents.py` | `LatentCache` (per-episode `.npy`, one open per read), `LatentWindowDataset` (one item per anchor), anchor helpers, `action_chunk` |
| `src/open_badger/models/predictive_critic.py` | Both critics. Registered as `vjepa_predictive_q_critic` and `vjepa_factorized_critic`. |
| `src/open_badger/models/vjepa.py` | V-JEPA 2.1 loading and `encode_clips` (used by the cache script) |
| `src/open_badger/models/registry.py` | `ModelRegistry`, the `ValueCritic` base, the Qwen/DINOv2/pooled V-JEPA critics |
| `src/open_badger/training/training.py` | `load_training_config` (variants and overrides), `train`, `evaluate` |
| `src/open_badger/training/checkpointing.py` | Rolling checkpoints plus named snapshots (`best/`, `final/`) |
| `src/open_badger/training/critic_evaluation.py` | AUROC, Monte Carlo and n-step advantages, advantage summaries, same-task action swapping |
| `scripts/convert_robocasa.py` | RoboCasa v2.1 to v3.0, merge tasks, write `episode_outcomes.json` |
| `scripts/prepare_critic_split.py` | Fixed test split and train-only q01/q99 statistics |
| `scripts/cache_vjepa_latents.py` | Build the latent cache (GPU) |
| `scripts/train.py` | Training entry point for every model |
| `scripts/evaluate_factorized_critic.py` | Duration, failure, penalty sweep and advantages on valid or test |
| `scripts/evaluate_action_sensitivity.py` | How much outputs move when only the actions change |

## 5. Configuration

Training jobs live in `configs/training/` and name a model file, a data file and a strategy. Model files for
critics are in `configs/models/critics/`; they are not VLAs, so they are not under `vla/`.

- `model.variant`: a model file may hold shared settings plus named `variants`. `vjepa2.1-vitb.yaml` has
  `value_critic` (pooled value critic) and `predictive` (the transformer critics).
- `model.overrides` and `data.overrides` in a job file are deep-merged on top (lists are replaced). This is how
  one variant serves several jobs without copies.

| Job (`configs/training/`) | What it is |
|---|---|
| `critics/latent/q_critic.yaml` | Reference 17-task Q critic. Penalty 1200, support [-2400, 0], batch 32, validation every 500. Keep unchanged for reproducibility. |
| `critics/latent/experiments/q_critic_penalty600.yaml` | Same critic, penalty 600, support [-1650, 0], batch 64 x 2 accumulation, schedule scaled to the larger batch |
| `critics/latent/factorized.yaml` | Factorized critic, action conditioned. Support [0, 1050] steps, batch 64 x 2, best snapshot by validation return MAE at C=1200 |
| `critics/latent/experiments/factorized_state_only.yaml` | Identical but `use_actions: false`; the `V(s)` critic for advantages |
| `critics/latent/experiments/q_critic_droid.yaml` | Q critic on the 40-episode DROID set (384 px cache, one task) |
| `critics/recap/qwen3.5-2b.yaml`, `critics/image/dinov2.yaml`, `critics/image/vjepa2.yaml` | Older pooled single-frame critics (Qwen3.5, DINOv2, V-JEPA) |

Shared settings of the RoboCasa critics (`configs/data/robocasa_predictive_critic.yaml`, `vjepa2.1-vitb.yaml`):
256 px, cameras `robot0_agentview_left/right` and `robot0_eye_in_hand`, anchor stride 16, history 4 frames at
0.2 s, 16 actions, AdamW lr 3e-4 (betas 0.9/0.95, weight decay 0.01, clip 1.0), cosine schedule, 5 epochs.
The penalty-600 and factorized jobs use batch 64 with 2 accumulation steps (global 128).

`data.source_filter` (`sources: [rollout]`, `policy_prefixes: [gr00t]`) keeps human demonstrations out of the
critic data: `scripts/train.py`, the sweep runner and `scripts/analyze_latent_distances.py` drop non-matching
episodes from train, validation and test through `open_badger.data.excluded_episodes`. Remaining episodes keep
their split assignment (`meta/critic_split.json` is not rewritten, and its q01/q99 statistics still include
humans), and a missing or unknown `source`/`policy` raises instead of being guessed. Delete the key to train on
every source again. Checkpoints trained before the filter (including `A_100`) saw human demonstrations.

## 6. Data pipeline (RoboCasa, 17 tasks)

Source: the RoboCasa `pretrain_atomic` release, one `<Task>/lerobot` directory per task (LeRobot v2.1).

```bash
# 1. download each task's pretrain_atomic/<Task>/lerobot into datasets/robocasa/pretrain_atomic (hf download)
# 2. convert to v3.0, merge, write outcomes (CPU; run as root in docker, output is root-owned)
./container.sh run python3 scripts/convert_robocasa.py --source datasets/robocasa/pretrain_atomic --output datasets/robocasa-atomic-17
# 3. fixed test split and train-only q01/q99 (refuses to overwrite without --force)
./container.sh run python3 scripts/prepare_critic_split.py --root datasets/robocasa-atomic-17
# 4. latent cache (GPU, about 255 GB at 256 px)
./container.sh run python3 scripts/cache_vjepa_latents.py --config configs/training/critics/latent/q_critic.yaml
```

Facts about the data:

- 4,852 episodes, 2,456,658 frames (human demonstrations plus GR00T rollouts). 1,449 episodes fail, all of
  them rollouts (29.9% overall). Longest labeled episode is 1,050 frames, so the longest return span at
  penalty `C` is `1049 + C`.
- Test split: 444 episodes (10%, seed 0, stratified by task, source and outcome), in
  `meta/critic_split.json` together with the train-only q01/q99 action and state statistics. Never change it
  after a run uses it.
- Validation is the dataset's own `valid` split (485 episodes), grouped as `<task>/<outcome>` (34 groups).
- Anchors (one per 16 frames of the labeled part): 93,547 train, 11,482 validation, 10,732 test. The anchor
  failure rate (about 54% on test) is higher than the episode rate because failed episodes are long.
- The cache holds BF16 latents `[3 cameras, 512 tokens, 768]` per clip at `datasets/robocasa-atomic-17-vjepa256`.
  `LatentCache.check` compares cameras, history, anchor stride and horizon but **not** image size; a size
  mismatch surfaces as a shape error on the first batch.
- Other datasets present locally: `robocasa-atomic` (6 tasks, older), `molmoact2-droid-put-everything-in-box`
  (40 episodes) with its 384 px cache `droid-vjepa384`. The 17-task cache replaced the old 384 px RoboCasa cache.

## 7. Running things

`./container.sh run ...` mounts the repo and forwards `WANDB_API_KEY`. The experiments here used raw
`docker run` with explicit limits; either works.

```bash
docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY \
  open-badger:dev scripts/train.py \
  --config configs/training/critics/latent/factorized.yaml \
  --checkpoint-dir outputs/checkpoints/factorized-17task \
  --wandb --wandb-run-name factorized-17task
```

- **Always pass a unique `--checkpoint-dir`.** The default path is keyed by model name, dataset id and strategy,
  so two runs of the same model overwrite each other.
- Checkpoints: `.../<model>/local/full_finetune/checkpoint-<step>` (rolling, `keep_last_n`). If
  `training.checkpointing.best_metric` is set (the factorized job uses `val/expected_return_mae`, lower is
  better), the run also writes `best/` and `final/` (model weights and metadata, never pruned).
- Evaluation (GPU), against a checkpoint directory, on `--split valid` or `--split test`:

```bash
# same docker prefix, entrypoint python
scripts/evaluate_factorized_critic.py --config <job.yaml> --checkpoint <dir>/best --split test --wandb
scripts/evaluate_action_sensitivity.py --config <job.yaml> --checkpoint <dir>/best --split test --wandb
```

  Reports are written as JSON inside the checkpoint folder (`evaluation-<split>.json`,
  `action-sensitivity-<split>.json`); a later `best/` snapshot replaces that whole folder, so use `--output`
  when training is still running. Advantages run only when a state-value source is given:
  `--state-critic-config/--state-critic-checkpoint` (a critic trained with `use_actions: false`) and/or
  `--marginal-samples N`.
- Tests run on CPU: `docker run --rm --entrypoint python -v $PWD:/workspace/open-badger -w /workspace/open-badger
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger -e CUDA_VISIBLE_DEVICES= open-badger:dev -m pytest -q tests`.

## 8. Results so far

| Run | Outcome |
|---|---|
| 6 tasks, Q critic, loss weight 10 | Best validation Q cross-entropy about 3.37 at update 2,000; overfit afterwards (cross-entropy, MAE flat). A first run with weight 0.1 crashed on a file-descriptor leak (fixed: one open per cache read). |
| 6 tasks, state-only (no action tokens), weight 10 | Matched the action-conditioned run, so the Q critic was not using its actions. |
| 17 tasks, Q critic, penalty 1200 (reference) | Larger and more diverse data generalized much better. Final validation: return MAE 314.58, expected bucket error 26.22 (the same quantity as MAE in 12-unit bins), exact-bin accuracy 18.02%, future L1 0.42689. |
| 17 tasks, factorized, test split, best checkpoint (update 1,125) | See below. |
| 17 tasks, Q critic, penalty 600 | Run finished; results not recorded here. |
| DROID 40 episodes, Q critic | Ran (log in `outputs/logs/train-droid-lambda10.log`); results not summarized here. |

Factorized critic, 10,732 test anchors:

| Metric | Value |
|---|---|
| Duration: cross-entropy / exact-bin accuracy / expected-duration MAE | 3.601 / 12.4% / 115.2 steps (bins are 5.25 steps, so accuracy is not comparable to the reference) |
| Failure: AUROC / BCE / Brier / accuracy | 0.910 / 0.412 / 0.127 / 82.5% |
| Failure calibration (mean predicted vs actual) | 0.544 vs 0.541 overall; CloseFridge under-predicts (0.279 vs 0.432) |
| Failure AUROC by episode progress (fifths) | 0.839, 0.871, 0.929, 0.942, 0.951 |
| Hardest task | PickPlaceCounterToCabinet (AUROC 0.769) |
| Return MAE at C=1200 | 336.9 probability-weighted, 319.9 hard (reference 314.58, on validation) |
| Future-latent L1 | 0.4222 |

The failure head overfit: validation failure BCE rose from about 0.39 to 0.58 to 0.60 after update 1,125 while
duration cross-entropy stayed flat. Only the best checkpoint has been evaluated.

Penalty sweep (test, MAE; probability-weighted / hard): C=0 115.2 / 115.2; 300 163.9 / 162.6; 600 220.1 / 215.0;
900 278.1 / 267.5; 1200 336.9 / 319.9; 1800 455.8 / 424.8; 2400 575.6 / 529.7. MAE divided by the mean true return
is about 0.366 for every `C >= 600`.

## 9. Failure penalty: what is and is not decided

- The critic's heads never see `C`; it only enters when Q or an advantage is formed. The sweep evaluates the
  same checkpoint at `C` in `[0, 300, 600, 900, 1200, 1800, 2400]` with ground truth recomputed for each.
- **No code selects a `C`.** Return MAE cannot select it (it falls as `C` falls; `C = 0` would always win). The
  only special value is `C = 1200`, kept as the headline for comparison with the reference run and as the
  best-checkpoint metric. The intended selector is downstream policy improvement, which has not been run.
- For the Monte Carlo advantage with a state-value `V`, `A(C) = (-steps - E[duration]) - C * (failed - P(fail))`:
  `C` only sets how much outcome surprise counts against duration surprise.
- At penalty 600 the return distributions of successes and failures overlap in range but little in mass:
  success anchors in `[-1032, -600]` are 1.0% of success anchors, and 98.7% of anchors in the overlap range are
  failures. `pred_success_mass` (probability above `-failure_penalty`) is therefore close to, but a slight
  underestimate of, success probability, and should be compared with the data's mass above `-C`, not with
  `true_success_rate`. At penalty 1200 there is no overlap.

## 10. Open items

1. Choose the failure-penalty candidates and the rule that weeds them out; run policy fine-tuning to confirm.
2. Evaluate `final/` against `best/` for the factorized run; the failure head overfits early.
3. Train the state-only factorized critic, then run the advantage section of the evaluation script.
4. Run the action-sensitivity script. The 6-task result suggests actions are ignored with one recorded action
   per state; the 17-task model has not been checked.
5. Compare critics on the same split (the reference numbers are validation, the factorized report is test).
6. Not done: cross-fitting for in-sample advantage labels, HL-Gauss targets, post-training V-JEPA on this data,
   adding further rollout sources beyond human and GR00T.

## 11. W&B layout and metric glossary

Validation metrics are filed so the headline losses stand alone: `val/` holds only `loss_total`, `loss_q`,
`loss_pred` (plus `loss_duration` and `loss_outcome` for the factorized critic); other pooled metrics are under
`val_metrics/`; per task and outcome metrics under `val_groups/<task>/<outcome>/`. Training metrics are under
`train/`. `train/loss` and `val/loss_total` are the same objective.

| Metric | Meaning |
|---|---|
| `loss_q` | Cross-entropy of the return distribution (Q critic) |
| `loss_duration`, `loss_outcome` | Duration cross-entropy and failure BCE (factorized) |
| `loss_pred`, `loss_pred_weighted` | Future-latent L1 and the same times its weight |
| `loss_total` | The full training objective, evaluated with dropout off in validation |
| `accuracy` | Exact-bin match of the argmax bin |
| `mean_abs_bin_error`, `expected_abs_bin_error` | Bin distance of the argmax / expected bin |
| `expected_return_mae` | Mean absolute error of the expected return, in return units (Q: the head; factorized: reconstructed at the default `C`) |
| `normalized_return_mae` | `expected_return_mae` divided by the batch's mean absolute true return (Q critic only) |
| `pred_success_mass`, `true_success_rate` | Q critic: mass above `-failure_penalty`, and the actual success rate (see section 9) |
| `expected_duration_mae` | Steps, factorized |
| `outcome_accuracy`, `brier`, `mean_pred_failure_prob`, `actual_failure_rate` | Failure head quality and calibration (factorized) |
| `expected_return_mae_hard`, `expected_return_bucket_error` | Hard-threshold reconstruction MAE; MAE in units of one return bin (factorized) |
| `grad_qp_*` | Q critic: dot, cosine and weighted ratio of the Q and prediction gradients, global and `_blockN` |
| `grad_norm_*`, `grad_wnorm_*`, `grad_cos_*_*`, `grad_ratio_*_to_*` | Factorized: per-objective gradient norms (raw and weighted), pairwise cosines, weighted ratios, global and `_blockN` |

Pooled validation metrics are batch-size weighted means of per-batch values, so AUROC, per-stage and
per-task discrimination come only from the evaluation script.

## 12. Gotchas

- Files written from docker are root-owned. Reading a snapshot or dataset from the host may fail with
  permission errors; `best/` and `final/` are now created readable, but rolling checkpoints and datasets are
  not. Use docker for those, or `chmod -R a+rX`.
- Data loader workers pass whole batches through shared memory: batch 64 with both clips is about 0.3 GB, so
  4 workers need `--shm-size` of at least 4g.
- `scripts/` is not a package, but tests import `scripts.*`; the evaluation scripts add the repo root to
  `sys.path` for the same reason.
- Resuming a run is rejected if the checkpoint identity changed; that identity includes the `value` block, so
  even an evaluation-only change to `failure_penalty` blocks a resume.
- `ReturnConfig.max_episode_length` sizes the bin grid, so changing it changes the targets and the checkpoint
  identity.
- Do not regenerate the latent cache to change anything but the encoder input (image size, cameras, history,
  stride, horizon); everything else reads from it.

## 13. Scaling sweeps

`scripts/run_sweep.py` runs the experiments of `configs/sweeps/critic_scaling.yaml` one after another, each in
its own `scripts/train.py` process (so GPU memory is released between them). All use the original Q critic,
failure penalty 1050, support [-2100, 0] in 201 bins, batch 64 x 2 accumulation, learning rate 3e-4,
prediction weight 10, five epochs, the existing 256 px cache, and the same initialisation seed (42). The
sweep config's `require` block fails planning if the composed job drifts from that.

- **Sweep A (`A_6p25`, `A_12p5`, `A_25`, `A_50`, `A_100`)**: all 17 tasks; nested subsets of the training pool
  stratified by (task, outcome), so every subset is contained in the next and each (task, outcome) share is
  within one episode of proportional. Validation is the full validation split (485 episodes, 11,482 anchors).
- **Sweep B (`B_t03` to `B_t17`)**: 3, 6, 9, 12 and 17 nested tasks, the same 690 training episodes in each
  (`episode_budget: auto` is the most the 3-task set can supply, 230 per core task), split equally over the
  tasks. Core tasks `CoffeeSetupMug`, `PickPlaceCounterToCabinet`, `TurnOnMicrowave` are always included and
  validation is only their validation-split episodes (86 episodes, 1,986 anchors), identical in every
  experiment. Success rate of the training episodes varies with the task mix (0.60 to 0.70).
- The fixed test split is never in any training or validation list; planning checks that the three are disjoint.
- Each experiment writes under `outputs/sweeps/critic_scaling/<id>/`: `job.yaml` (the generated job; the
  episode lists are `data.overrides`), `train.log`, `status.json`, `checkpoints/` (with `best/` and `final/`),
  and `outputs/sweeps/critic_scaling/manifests/<id>.json` lists its episodes and counts. Nothing in the cache
  is copied. Warmup (5% of updates), validation cadence (about 12 per run) and checkpoint cadence scale with each
  experiment's update count; only the last 2 rolling checkpoints are kept.
- `results.csv` and `results.json` (rebuilt after every experiment) hold, for the best and the final
  validation: `expected_return_mae`, `support_normalized_mae` (MAE / 2100), `expected_bucket_error`
  (`val/expected_abs_bin_error`), `loss_q`, `loss_pred`, `accuracy`; plus train and validation episode and
  anchor counts, planned and actual optimizer updates, best step, training seconds and attempts. "Best" is
  the validation with the lowest `val/expected_return_mae`, so it is selected on the same data it is reported
  on. `plan_mismatches` lists any difference between the planned and the training-reported counts.
  `support_normalized_return_mae` is also logged to W&B as a validation metric.
- Planned total: 10,243 optimizer updates over 10 experiments (A_100 alone is 3,655).

Flags: `--dry-run` prints the matrix and launches nothing; `--sweep A|B|all`; `--experiment <id>`;
`--resume` continues unfinished experiments from their latest checkpoint and skips completed ones;
`--force` moves an experiment's earlier directory to `_superseded/` and restarts it; `--no-wandb`. Without
`--resume`, an experiment that has unfinished state stops the launch rather than being overwritten; completed
experiments are always skipped. Ctrl-C or `docker stop` marks the running experiment `interrupted` and stops
the sweep; a failed experiment is logged and the sweep continues (exit code 1 at the end).

```bash
D="docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY open-badger:dev scripts/run_sweep.py"
$D --dry-run                       # plan only (also fine with CUDA_VISIBLE_DEVICES= and no --runtime)
$D                                 # both sweeps
$D --sweep A
$D --sweep B
$D --experiment B_t06
$D --resume                        # after an interruption
```
