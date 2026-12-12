# 03 Critic experiments: scaling, ablations and the ResNet-18 baseline

Every other critic of the paper. All of them are overrides of the same two masters as the
[final critic](../02-final-critic/README.md) ([models/latent_critic.yaml](../../configs/models/latent_critic.yaml) and
[data/robocasa_latents.yaml](../../configs/data/robocasa_latents.yaml)); each file below lists only what differs.
Needs [01-data](../01-data/README.md) and one 16 GB GPU. `$BADGER` is defined in [00-environment](../00-environment/README.md).

| Experiment | Config | Differs from the final critic | Paper |
|---|---|---|---|
| Data and task scaling | [scaling.yaml](../../configs/experiments/critic/scaling.yaml) | 10 + 5 runs of the action-conditioned critic on nested episode subsets | Fig. 2 |
| Action-conditioned critic Q(s, a) | [jepa_action_conditioned.yaml](../../configs/experiments/critic/jepa_action_conditioned.yaml) | 16 action tokens; original split | Table 1 |
| Action-free V(s), original split | [jepa_state_value_original_split.yaml](../../configs/experiments/critic/jepa_state_value_original_split.yaml) | original split (the pairing for the action ablation) | Table 1 |
| Divergence-weighted V(s) | [jepa_state_value_divergence_weighted.yaml](../../configs/experiments/critic/jepa_state_value_divergence_weighted.yaml) | value loss weighted by divergence onset; original split | Table 1 |
| ResNet-18 V(s) | [resnet18_state_value.yaml](../../configs/experiments/critic/resnet18_state_value.yaml) | single-frame ResNet-18 on camera frames instead of V-JEPA latents; revised split | Table 1 |

The original split is `critic_split.json`, the revised one `critic_split_jepa_critic_1.json` (see step 01).

## Scaling sweeps (Fig. 2)

```bash
$BADGER sweep --config configs/experiments/critic/scaling.yaml --dry-run     # print the plan, launch nothing
$BADGER sweep --config configs/experiments/critic/scaling.yaml               # run everything, one run after another
$BADGER sweep --sweep A                                                      # or one sweep
$BADGER sweep --resume                                                       # continue unfinished runs
```

- **Sweep A** (`A_6p25` ... `A_100`): 6.25%, 12.5%, 25%, 50% and 100% of the training episodes of all 17 tasks, nested
  and stratified by task and outcome. Validation: the full validation split.
- **Sweep B** (`B_t03` ... `B_t17`): 3, 6, 9, 12 and 17 tasks with the same number of training episodes, always
  including CoffeeSetupMug, PickPlaceCounterToCabinet and TurnOnMicrowave; validation uses only those three tasks.
- All runs share seed 42, the final critic's architecture and optimizer, and a schedule scaled to their number of
  updates. The `require` block of the config stops the sweep if a composed run drifts from the settings above.
- Results: `outputs/critic_scaling/results.csv` (best and final validation metrics per run) and one folder per run
  with its job file, log and checkpoints.

## Single runs

Train each with its own checkpoint directory (the default is shared by runs of the same model):

```bash
$BADGER train --config configs/experiments/critic/jepa_action_conditioned.yaml \
  --checkpoint-dir outputs/checkpoints/jepa_action_conditioned --wandb --wandb-run-name jepa_action_conditioned
$BADGER train --config configs/experiments/critic/jepa_state_value_original_split.yaml \
  --checkpoint-dir outputs/checkpoints/jepa_state_value_original_split --wandb --wandb-run-name jepa_state_value_original_split
$BADGER train --config configs/experiments/critic/jepa_state_value_divergence_weighted.yaml \
  --checkpoint-dir outputs/checkpoints/jepa_state_value_divergence_weighted --wandb --wandb-run-name jepa_state_value_divergence_weighted
$BADGER train --config configs/experiments/critic/resnet18_state_value.yaml \
  --checkpoint-dir outputs/checkpoints/resnet18_state_value --num-workers 3 --wandb --wandb-run-name resnet18_state_value
```

`--num-workers 3` keeps the ResNet run's data loading inside host memory (6 workers were killed at validation).

## Evaluate (Table 1)

Every critic is scored the same way, on the test split, from its `best` snapshot (the post-divergence columns use the
phases of the onsets in [analysis/divergence_onsets.yaml](../../configs/analysis/divergence_onsets.yaml)):

```bash
$BADGER evaluate value --config configs/experiments/critic/<experiment>.yaml \
  --checkpoint outputs/checkpoints/<experiment>/<model>/local/full_finetune/best --split test
```

with `<model>` = `latent_critic`, or `resnet18_image_critic` for the baseline. Add `--all-sources` for a critic trained
under a rollout-only data filter. Reports go to `<checkpoint>/evaluation-test/`.
