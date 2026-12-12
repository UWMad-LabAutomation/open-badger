# 05 Advantage labels and thresholds

Scores the 150 VLA episodes with the final critic and turns the scores into the advantage indicator that conditions
RECAP and RECAP+.

Needs [02-final-critic](../02-final-critic/README.md) (the `best_autonomous` snapshot) and the subset from
[01-data](../01-data/README.md). Config: [configs/analysis/advantages.yaml](../../configs/analysis/advantages.yaml). One GPU, a few
minutes. `$BADGER` is defined in [00-environment](../00-environment/README.md).

## 1. Advantages

```bash
$BADGER analyze advantages --stages infer labels
$BADGER analyze advantages --stages counts analyze curves      # optional diagnostics and plots
```

For every anchor chunk of the subset's episodes: the n-step advantage `A(t) = R(t:t+16) + V(t+16) - V(t)` (n = 16, in
return units; one return bin is 10.5), using the critic's values and the recorded rewards, with the terminal handling
(a success ends at value 0, a failure at -1050). Each chunk also gets its divergence phase and its RECAP+ weight (0.25 if the
whole chunk ends before the task's onset, otherwise 1).

Outputs in `outputs/advantage_labels/`: **`advantage_labels.parquet`** (what GR00T reads), `counts.csv`, `episodes.csv`,
`inference.json`, per-split predictions, and the diagnostics and curve plots of the optional stages.

## 2. Thresholds

```bash
$BADGER groot thresholds
```

Prints the per-task advantage quantiles of the subset and, for 30%, 40% and 50% positive rollout chunks, the threshold
that yields that share (`outputs/groot/threshold_proposals.csv`). A chunk is labelled "Advantage: positive" when its
advantage exceeds its task's threshold; human demonstrations are always positive. The paper uses the threshold at which
40% of autonomous rollout chunks are positive (the 60th percentile):

| Task | Threshold |
|---|---|
| PickPlaceCounterToCabinet | 5.21 |
| CoffeeSetupMug | 5.28 |
| OpenDrawer | 4.40 |

They are in `labels.epsilon` of [configs/models/groot_n1_5.yaml](../../configs/models/groot_n1_5.yaml). A critic you train
yourself gives slightly different values: copy the 40% rows of your `threshold_proposals.csv` into that block before
step 06 (training refuses to start with a null threshold).
