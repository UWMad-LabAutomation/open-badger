# State-value critic with the uniform value loss

The final critic of the project: an action-free distributional value critic `V(s)` over frozen V-JEPA 2.1
latents, trained with the plain cross-entropy loss. Its values feed the offline n-step advantages of
`scripts/generate_advantage_labels.py`. Divergence weighting is applied to the advantage-conditioned policy
objective, not to this critic.

Config: `configs/training/train_vjepa_state_value_critic_uniform.yaml`. It is the A_100 recipe of
`configs/sweeps/critic_scaling.yaml` with the changes listed under "Differences from A_100".

```bash
docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY \
  open-badger:dev scripts/train.py \
  --config configs/training/train_vjepa_state_value_critic_uniform.yaml --all-sources \
  --checkpoint-dir outputs/checkpoints/state-value-uniform \
  --wandb --wandb-run-name state-value-uniform
```

## Data and labels

- RoboCasa atomic, 17 tasks, `datasets/robocasa-atomic-17`; latents cached in `datasets/robocasa-atomic-17-vjepa256`
  (V-JEPA 2.1 ViT-B, 256x256, three cameras, 4-frame observation history spaced 0.2 s, 512 tokens of dimension 768
  per camera). The encoder is not part of the model, so it is frozen by construction.
- Training: 3,923 episodes, autonomous GR00T rollouts and human demonstrations (`--all-sources` sets
  `source_filter: null`). Validation: the 485 episodes with `split: valid`. The 444 test episodes of
  `meta/critic_split.json` are never trained on. Train, validation and test are the A_100 partitions.
- Anchors are every 16th labeled frame of an episode. A success is labeled up to its first success frame; a failure
  over all its frames. With `T` labeled frames, anchor `t` has the return

      G(t) = -c (T - 1 - t) - P [episode failed],     c = 1,  P = 1050.

- Returns are discretized on `K = 201` bins covering `[-2100, 0]`, bin `j` at `r_j = -2100 j / 200` (width 10.5). The
  target class is `y = round(200 clip(G / -2100, 0, 1))`; class 0 is the best return.

## Model

Unchanged `vjepa_predictive_q_critic` with `input.use_actions: false`. The cached visual tokens are projected to
width 384 with camera, time, row and column position embeddings. The sequence also holds 128 learned latent
tokens, one readout token, a task embedding and the 4-step robot-state history. Four transformer blocks (6 heads,
FFN 1152, dropout 0.1) cross-attend to the visual tokens. A head `Linear(384, 512) - GELU - Linear(512, 201)` on
the readout token gives logits `z` and `p = softmax(z)`. A decoder attends over the shared tokens and predicts the
cached latents of the clip 16 frames ahead. It never feeds into the value.

The value estimate is `V(s) = sum_j p_j r_j`. Normalization uses the q01 / q99 statistics of
`critic_split.json` (state only; saved in `run_manifest.json`).

## Loss

For a batch `B` with value classes `y_i` and future-clip targets `x_i` (anchors whose future clip ends inside the
labeled frames, `B_f`):

    L_value      = (1 / |B|)   sum_i  -log p_{i, y_i}
    L_prediction = (1 / |B_f|) sum_{i in B_f} mean | x_hat_i - x_i |       (L1 over all latent entries)
    L            = L_value + 10 L_prediction

There is no per-sample weight. The `supervision_weighting` block uses `profile: uniform`, which trains with the
plain path above (the profile object is not applied to the loss); its `onsets` only define the evaluation phases.
Gradients are accumulated over 2 micro-batches of 64 (effective batch 128).

## Optimization

AdamW, one parameter group, learning rate 3e-4, betas (0.9, 0.95), eps 1e-6, weight decay 0.01, gradient-norm clip
1.0, bf16 autocast on CUDA. Cosine schedule: linear warmup over 183 updates, then cosine decay to 3e-6 at the last
update. 5 epochs = 3,655 updates over 93,547 training anchors (the A_100 count), seed 42 (also the data order).
Validation every 305 updates and every 366 updates a rolling checkpoint (last 2 kept).

## Evaluation and snapshots

Validation metrics are unweighted. Per group and pooled: cross-entropy, expected-return MAE
`|sum_j p_j r_j - G|`, expected-bin error, accuracy, success mass. Groups are `<task>/<source>/<outcome>`; pooled
`val/...`, `val_autonomous/...` (rollouts) and `val_human/...`.

Divergence phases come from each task's onset `o` (training-set 75% visual / 25% proprioceptive joint
channel): pre `t < o - 16`, transition `o - 16 <= t <= o + 16`, post `t > o + 16`. Tasks without a sustained
onset (CloseFridge, CloseToasterOvenDoor, OpenStandMixerHead, PickPlaceDrawerToCounter, SlideDishwasherRack,
TurnOnMicrowave, TurnOnSinkFaucet) have no phase. Pooled metrics are `val_autonomous/<phase>_<metric>`.

Three snapshots are kept besides the rolling checkpoints, each overwritten whenever its metric improves:

| snapshot | metric (lower is better) |
|---|---|
| `best` | `val/expected_return_mae` (overall validation) |
| `best_autonomous` | `val_autonomous/expected_return_mae` |
| `best_post_divergence` | `val_autonomous/post_expected_return_mae` |

`final` is the last update. `scripts/evaluate_value_critic.py` scores any of them without weights, per task,
timestep, source, outcome and phase, plus the train-versus-held-out gap.

## Differences from A_100

| | A_100 | this run |
|---|---|---|
| action tokens | yes | no (`use_actions: false`) |
| human demonstrations in training | yes (explicit episode list) | yes (`source_filter: null`, split file) |
| training / validation episodes | 3,923 / 485 | 3,923 / 485 (same sets) |
| value loss | plain CE | plain CE |
| validation groups | `<task>/<outcome>` | `<task>/<source>/<outcome>` plus autonomous and human pools |
| best snapshots | `best` | `best`, `best_autonomous`, `best_post_divergence` |

Everything else (architecture, 201 bins over [-2100, 0], penalty 1050, optimizer, schedule, batch, epochs, seed,
prediction weight 10) is the A_100 configuration; `tests/training/test_supervision_weights.py` checks this config
against the divergence-weighted one, which was built from A_100.

## Recorded with every run

`<checkpoint-dir>/.../run_manifest.json`, written before training: the resolved model and data configs,
return config, parameter counts (total, trainable, per module), normalization statistics, training and validation
episode ids with counts by task, source and outcome, anchor counts, test episodes, Python / torch / device, the
command line and the code revision (commit, whether the tree is dirty, a hash of the tracked diff, changed paths).
Each snapshot's `metadata.json` holds the identity of the run and the full validation metrics at its update.
