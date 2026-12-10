# Experiments

Last updated: 2026-12-10. The state, results and open questions of the critic work. How to run things is in
[training.md](training.md) and [analysis.md](analysis.md).

The goal is a RECAP-style critic: a model that scores robot states (and actions) by expected return, so that
advantages can condition or filter policy fine-tuning. GR00T post-training is the intended consumer. Policy
fine-tuning has **not** been launched yet.

## Status

| Item | State |
|---|---|
| Data | RoboCasa atomic, 17 tasks, 4,852 episodes. Converted, split and cached at 256 px. |
| Q critic, 17 tasks, penalty 1200 (`critics/latent/q_critic.yaml`) | Trained. The reference run: validation return MAE 314.58. |
| Factorized critic | Trained, and evaluated on the test split at its best checkpoint. Return MAE at C=1200 is 336.9. Failure AUROC 0.910. |
| Q critic, penalty 600 | Trained (`outputs/checkpoints/predictive-q-penalty600`). Not evaluated; it has no best snapshot. |
| Scaling sweeps A and B | Implemented and dry-run checked. A_100 is the recipe the state-value critics reuse. |
| Divergence-weighted `V(s)` | Trained. It supplies the critic of the advantage labels. |
| Final uniform `V(s)` (`critics/latent/state_value.yaml`) | See [below](#final-state-value-critic). |
| Failure-penalty selection | **Not decided.** |
| Offline advantage labels | Implemented (`analysis/advantages/`). |
| Action-sensitivity diagnostic | Implemented, never run on a real checkpoint. |

## Results

| Run | Outcome |
|---|---|
| 6 tasks, Q critic, prediction weight 10 | Best validation Q cross-entropy about 3.37 at update 2,000, then overfit. |
| 6 tasks, state-only | Matched the action-conditioned run, so the Q critic was not using its actions. |
| 17 tasks, Q critic, penalty 1200 | Generalized much better. Validation return MAE 314.58, expected bucket error 26.22, exact-bin accuracy 18.02%, future L1 0.42689. |
| 17 tasks, factorized, test, best checkpoint (update 1,125) | See below |
| DROID, 40 episodes, Q critic | Ran (`outputs/logs/train-droid-lambda10.log`). Results not summarized. |

Factorized critic, 10,732 test anchors:

| Metric | Value |
|---|---|
| Duration: cross-entropy / exact-bin accuracy / expected-duration MAE | 3.601 / 12.4% / 115.2 steps (5.25-step bins) |
| Failure: AUROC / BCE / Brier / accuracy | 0.910 / 0.412 / 0.127 / 82.5% |
| Failure calibration (mean predicted vs actual) | 0.544 vs 0.541. CloseFridge under-predicts (0.279 vs 0.432). |
| Failure AUROC by episode progress (fifths) | 0.839, 0.871, 0.929, 0.942, 0.951 |
| Hardest task | PickPlaceCounterToCabinet (AUROC 0.769) |
| Return MAE at C=1200 | 336.9 probability-weighted, 319.9 hard (reference: 314.58, on validation) |

The failure head overfit: validation failure BCE rose from about 0.39 to 0.60 after update 1,125. Penalty sweep
(test MAE, probability-weighted / hard):

| C | 0 | 300 | 600 | 900 | 1200 | 1800 | 2400 |
|---|---|---|---|---|---|---|---|
| MAE | 115.2 / 115.2 | 163.9 / 162.6 | 220.1 / 215.0 | 278.1 / 267.5 | 336.9 / 319.9 | 455.8 / 424.8 | 575.6 / 529.7 |

MAE divided by the mean true return is about 0.366 for every `C >= 600`.

## Failure penalty

- The factorized heads never see `C`. It only enters when Q or an advantage is formed.
- **No code selects a `C`.** Return MAE falls as `C` falls, so it cannot select one. `C = 1200` is kept as the
  headline, for comparison with the reference run. The intended selector is downstream policy improvement.
- For the Monte Carlo advantage with a state value, `A(C) = (-steps - E[duration]) - C * (failed - P(fail))`. `C`
  only sets how much outcome surprise counts against duration surprise.
- At penalty 600, success and failure returns overlap in range but little in mass. 98.7% of the anchors in the
  overlap are failures. `pred_success_mass` should therefore be compared with the data's mass above `-C`.

## Latent distances and divergence

- Latent distances: on one smoke task the "nearly identical" latent pairs were different kitchens. Scene
  differences can swamp outcome differences.
- Six-task token divergence (training-pool GR00T rollouts, about 145 episodes per task):
  - Single tokens are weak: the token-averaged AUROC is 0.49 to 0.54, against a null of about 0.48.
  - All tokens combined reach 0.58 to 0.73. They beat the robot state alone (0.58 to 0.69) in five tasks.
  - Task-wide significant tokens (sustained in parentheses): PickPlaceCounterToCabinet 98 (45), CoffeeSetupMug 64
    (20), OpenDrawer 18 (0), PickPlaceDrawerToCounter 6 (1), OpenCabinet 0, TurnOnSinkFaucet 0.
  - The sustained tokens are mostly in the wrist camera, with onset around frames 96 to 160. Frames 0 to 32 are at
    the null.
  - Tokens chosen on one half rarely generalize to the other half.
- The 17-task study supplies the per-task divergence onsets used by the critics' loss weighting and phases. Seven
  tasks have no sustained onset: CloseFridge, CloseToasterOvenDoor, OpenStandMixerHead, PickPlaceDrawerToCounter,
  SlideDishwasherRack, TurnOnMicrowave and TurnOnSinkFaucet.

## Final state-value critic

An action-free distributional value critic `V(s)`, trained with the plain cross-entropy loss. Its values feed the
offline n-step advantages. Divergence weighting is applied to the advantage-conditioned policy objective, not to
this critic. It is the A_100 recipe with the changes listed under "Differences from A_100" below.

```bash
docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY \
  open-badger:dev -m open_badger train \
  --config configs/training/critics/latent/state_value.yaml --all-sources \
  --checkpoint-dir outputs/checkpoints/state-value-uniform \
  --wandb --wandb-run-name state-value-uniform
```

**Data and labels.**

- Training: 3,923 episodes, rollouts and human demonstrations (`--all-sources`). Validation: the 485 `valid`
  episodes. The 444 test episodes are never trained on. These are the A_100 partitions.
- Anchors are every 16th labeled frame. With `T` labeled frames, anchor `t` has the return
  `G(t) = -c (T - 1 - t) - P [failed]`, with `c = 1` and `P = 1050`.
- Returns use `K = 201` bins over `[-2100, 0]`. Bin `j` is at `r_j = -2100 j / 200`, a width of 10.5. The target
  is `y = round(200 clip(G / -2100, 0, 1))`.

**Model.** `latent_critic` with `input.use_actions: false` (see [models.md](models.md#latent-critics)). FFN 1152,
dropout 0.1. Normalization uses the state q01/q99 of `critic_split.json`, saved in the run manifest.

**Loss.**

    L_value      = (1 / |B|)   sum_i  -log p_{i, y_i}
    L_prediction = (1 / |B_f|) sum_{i in B_f} mean | x_hat_i - x_i |
    L            = L_value + 10 L_prediction

There is no per-sample weight. `supervision_weighting` uses `profile: uniform`, and its `onsets` only define the
evaluation phases.

**Optimization.**

- AdamW, learning rate 3e-4, betas (0.9, 0.95), eps 1e-6, weight decay 0.01, gradient clip 1.0, bf16 autocast.
- Linear warmup over 183 updates, then cosine decay to 3e-6.
- Gradients are accumulated over 2 micro-batches of 64.
- 5 epochs = 3,655 updates, seed 42.
- Validation every 305 updates, and a rolling checkpoint every 366 updates (the last 2 are kept).

**Snapshots**, each overwritten whenever its metric improves (lower is better):

| Snapshot | Metric |
|---|---|
| `best` | `val/expected_return_mae` |
| `best_autonomous` | `val_autonomous/expected_return_mae` |
| `best_post_divergence` | `val_autonomous/post_expected_return_mae` |

**Differences from A_100.**

| | A_100 | This run |
|---|---|---|
| Action tokens | yes | no |
| Human demonstrations in training | yes (explicit episode list) | yes (`source_filter: null`) |
| Validation groups | `<task>/<outcome>` | `<task>/<source>/<outcome>`, plus autonomous and human pools |
| Best snapshots | `best` | `best`, `best_autonomous`, `best_post_divergence` |

Everything else is the A_100 configuration: the architecture, the bins, the penalty, the optimizer, the schedule,
the batch, the epochs, the seed and the prediction weight. `tests/models/critics/test_critic_weighting.py` checks
this config against the divergence-weighted one.

## Open items

1. Choose the failure-penalty candidates and the rule that eliminates them, then confirm with policy fine-tuning.
2. Evaluate the factorized run's `final/` against its `best/`. The failure head overfits early.
3. Run the action-sensitivity diagnostic on the 17-task critics.
4. Compare critics on the same split. The reference numbers are on validation; the factorized report is on test.
5. Not done: cross-fitting for in-sample advantage labels, HL-Gauss targets, post-training V-JEPA on this data.
