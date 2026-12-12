# 04 Outcome divergence analysis

When do successful and failed autonomous rollouts of the same task separate in V-JEPA latent space and in the robot's
own state? The study gives the per-task divergence onsets that the critics and the VLA objectives use, and the
reference comparison with human demonstrations.

Config: [configs/analysis/divergence.yaml](../../configs/analysis/divergence.yaml), reading the data job
[experiments/divergence/autonomous_original_split.yaml](../../configs/experiments/divergence/autonomous_original_split.yaml)
(the original split, autonomous GR00T rollouts only). Needs [01-data](../01-data/README.md) (latent cache, original split)
and one GPU. `$BADGER` is defined in [00-environment](../00-environment/README.md).

```bash
$BADGER analyze divergence                                  # every stage, all 17 tasks
$BADGER analyze divergence --stage plots report             # re-run some stages; each resumes from its saved files
$BADGER analyze divergence --tasks OpenDrawer --frames 0 16 32    # quick smoke run
```

Stages: `visual` (per token), `state`, `joint` (visual and state combined), `cohort`, `temporal`, `reference`, `plots`,
`report`. Outputs under `outputs/divergence/`: for each of the two sets (`all`: every rollout; `train`: the training pool)
`<set>/{visual,state,joint}/<Task>/t<frame>.npz`, `<set>/temporal/*.csv` and `<set>/plots/`, plus `cohort/` and
`report/`.

## Results used elsewhere

- **Fig. 3 and Table 2**: the `train` set's per-task separation over time and the first sustained divergence frame per
  task.
- **Onsets**: the first sustained frame of the 75% joint channel in the `train` set, per task, are the values in
  [configs/analysis/divergence_onsets.yaml](../../configs/analysis/divergence_onsets.yaml) (null where no sustained
  divergence exists: 7 of 17 tasks). The critics' loss weighting and phase metrics and the GR00T RECAP+ chunk weights read
  them from that file, so the later steps do not need this one to run.

The statistics (distance definition, noise floors, permutation nulls, joint channels, cohorts) are described in
[docs/analysis.md](../../docs/analysis.md).
