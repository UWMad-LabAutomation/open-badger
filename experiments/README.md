# Experiments

One folder per step of the paper, in the order to run them. The folders only depend on earlier ones.

```text
01 data ──► 02 final critic ──► 05 advantage labels ──► 06 VLA post-training ──► 07 simulation evaluation
   │               │                      ▲
   │               └► 03 critic experiments
   └────────────────► 04 divergence analysis (its onsets are already in configs/analysis/divergence_onsets.yaml)
```

Steps 3 and 4 do not feed the VLA experiments. The onsets they produce are committed in
[configs/analysis/divergence_onsets.yaml](../configs/analysis/divergence_onsets.yaml), so steps 5 to 7 run without them.

| Folder | Produces | Used by |
|---|---|---|
| [00-environment](00-environment/README.md) | Images `open-badger:dev`, `:groot`, `:sim`; AWS roles and bucket | all |
| [01-data](01-data/README.md) | `datasets/robocasa-atomic-17`, two critic splits, `outputs/groot/subset.json`, the latent cache | 02 to 07 |
| [02-final-critic](02-final-critic/README.md) | `outputs/checkpoints/jepa_state_value` | 05, Table 1 |
| [03-critic-experiments](03-critic-experiments/README.md) | `outputs/critic_scaling`, four more critics | Fig. 2, Table 1 |
| [04-divergence-analysis](04-divergence-analysis/README.md) | `outputs/divergence` | Fig. 3, Table 2 |
| [05-advantage-labels](05-advantage-labels/README.md) | `outputs/advantage_labels/advantage_labels.parquet` | 06 |
| [06-vla-post-training](06-vla-post-training/README.md) | GR00T checkpoints on S3 | 07 |
| [07-sim-evaluation](07-sim-evaluation/README.md) | `outputs/sim/eval-1/report.md` | Table 3 |
