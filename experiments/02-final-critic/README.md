# 02 Final critic: V-JEPA state-value critic

The critic the paper uses for its advantage labels (`jepa-critic-1`): an action-free distributional value function V(s)
over frozen V-JEPA 2.1 latents. Config: [configs/experiments/critic/jepa_state_value.yaml](../../configs/experiments/critic/jepa_state_value.yaml),
which names the model master [models/latent_critic.yaml](../../configs/models/latent_critic.yaml) and the data master
[data/robocasa_latents.yaml](../../configs/data/robocasa_latents.yaml) and overrides nothing.

Needs step [01-data](../01-data/README.md) complete (revised split and latent cache), one GPU of 16 GB, `$BADGER` from
[00-environment](../00-environment/README.md).

## Train

```bash
$BADGER train --config configs/experiments/critic/jepa_state_value.yaml \
  --checkpoint-dir outputs/checkpoints/jepa_state_value --wandb --wandb-run-name jepa_state_value
```

Leave out `--wandb` to log to the console only. `--resume-from auto` continues an interrupted run from its newest
checkpoint. The run writes `run_manifest.json` (resolved configs, episode lists, parameter counts, code revision) next
to the checkpoints.

## What it trains

| | |
|---|---|
| Model | 4-block transformer (width 384, 6 heads), 128 latents reading three cameras, a 4-frame robot-state history and a task token; 11.6 M trainable parameters. The V-JEPA encoder is frozen and only used to build the cache |
| Targets | return `G(t) = -(T-1-t) - 1050 [failed]` in 201 bins over [-2100, 0] (10.5 per bin); auxiliary L1 loss on the latents 16 frames ahead, weight 10 |
| Data | 3,891 training episodes (human and rollout), one anchor per 16 frames; validation: the 485 `valid` episodes; test: 476 |
| Optimization | AdamW, lr 3e-4 (warmup 183 updates, cosine to 3e-6), betas (0.9, 0.95), weight decay 0.01, clip 1.0; batch 64 x 2 accumulation; 5 epochs = 3,610 updates; seed 42 |
| Snapshots | `best` (validation return MAE), `best_autonomous` (same, rollouts only), `best_post_divergence` (rollouts after each task's divergence onset) |

The advantage labels use `best_autonomous`. All three snapshots, the last two rolling checkpoints and `final` are in
`outputs/checkpoints/jepa_state_value/latent_critic/local/full_finetune/`. See [docs/models.md](../../docs/models.md)
for the architecture and the return conventions.

## Evaluate (Table 1)

```bash
$BADGER evaluate value --config configs/experiments/critic/jepa_state_value.yaml \
  --checkpoint outputs/checkpoints/jepa_state_value/latent_critic/local/full_finetune/best_autonomous --split test
```

Scores every test anchor with the plain value loss and the expected-return error, per task, source, outcome, frame and
divergence phase, and the train/held-out gap. Reports are written to `<checkpoint>/evaluation-test/`.
