# Analysis

Two studies over the 17-task RoboCasa latent cache, in `open_badger.analysis`. Each has a config in `configs/analysis/`
and a thin script. Neither trains anything or changes a critic, checkpoint, reward or latent. Helpers shared by both
are in `analysis/common.py`. How to run them for the paper: [04](../experiments/04-divergence-analysis/README.md) and
[05](../experiments/05-advantage-labels/README.md).

| Study | Package | Command | Config | Output |
|---|---|---|---|---|
| Outcome divergence | `analysis/divergence/` | `badger analyze divergence` | `divergence.yaml` | `outputs/divergence/` |
| Offline advantage labels | `analysis/advantages/` | `badger analyze advantages` | `advantages.yaml` | `outputs/advantage_labels/` |

Plots need matplotlib, which comes with the `analysis` extra of the dev image. Without it, the computing stages still run.

## Outcome divergence

Which V-JEPA tokens and robot-state dimensions differ between successful and failed rollouts of the same task at
the same frame, and when? The study covers every episode, with human demonstrations kept as a separate reference
population.

- **Populations.** Per task and cached timestep (stride 16), latents, robot states and joint distances are computed
  once for all active episodes:
  - H: successful human demonstrations;
  - S and F: successful and failed autonomous rollouts of a policy in `populations.policy_prefixes`.
  An episode with an unknown provenance stops the run.
- **Sets.** Statistics are taken from blocks of that matrix for two sets:
  - `all`: every rollout, with all humans as reference;
  - `train`: the training pool, with the training humans.
- **Visual, per token.** The 1,536 tokens (3 cameras x 2 tubelets x 16 x 16) are analysed separately. The distance
  at a token is the mean over its 768 channels of `|z_i - z_j|`.
- **Statistics.**
  - Mean SS, FF and SF distances (FP64 aggregation), and `rel_div = (SF - within) / within`, where `within` is the
    equal-weight mean of SS and FF.
  - A leave-one-out distance-discriminant AUROC and a kNN AUROC (k = 1, 10). That AUROC sits slightly below 0.5
    under the null, so compare it against the saved permutation null.
- **Noise floors.**
  - Episode bootstrap and 1,000 whole-episode label permutations, with the same keys at every timestep.
  - Family-wise max-|z| control.
  - Random split halves, matched-size subsamples, and a same-layout restriction (`scene_key: layout`).
  - A timestep needs at least `min_per_class` (6) successes and failures.
- **Reference.** HS against HF (prefix `ref__`): how much farther failures are from the humans than successes are.
  Human-human distances use the prefix `hh__`. All six distributions HH, SS, FF, HS, HF and SF exist.
- **Robot state.** The 16-D state: base pose, end-effector pose relative to the base, and gripper. Each dimension,
  groups, vectors, and motion over 4, 16, 32 and 64 frames.
- **Joint.** `d = alpha * d_visual / scale + (1 - alpha) * d_state / scale` for alpha in 0, 0.25, 0.5, 0.75, 1.
- **Temporal tables.** First reliable and first sustained (3 consecutive eligible timesteps) frame, peak,
  retention and recovery per token, state and joint channel. The `first_sustained_frame` of the 75% visual joint
  channel is the divergence onset that the critics use.
- **Cohorts.** Rollouts still active at each end frame, followed over every frame up to it.

Stages: `benchmark`, `visual`, `state`, `joint`, `cohort`, `temporal`, `reference`, `plots` and `report`. Each one
resumes from its saved files.

```bash
badger analyze divergence                    # every configured stage
badger analyze divergence --stage plots report
badger analyze divergence --tasks OpenDrawer --frames 0 16 32   # smoke run
```

Output per set: `<set>/{visual,state,joint}/<task>/tNNNNN.npz`, `<set>/temporal/*.csv`, `<set>/reference/` and
`<set>/plots/`. Shared files: `cohort/`, `report/` and `episodes.json`.

## Offline advantage labels

Scores every anchor chunk of the configured episodes (`episodes:`, the VLA subset) with a value critic, for
advantage-conditioned VLA post-training.

- **`counts`** (no critic): episodes and chunks per task, split, source and outcome.
- **`infer`** (GPU): `V(s)` of every anchor from each action-free critic of `critics:`. An action-conditioned critic is
  rejected.
- **`labels`**: `A(t) = R + V(t+n) - V(t)` with `n = advantage.n_step`, terminal rewards and zero terminal values. Each
  chunk also gets its divergence phase and its loss weight (`chunk_weights`: before, crossing, after or no onset).
  Written to `advantage_labels.parquet` with the split.
- **`analyze`**: distributions of train against held-out advantages (memorization); value quality and outcome separation
  after the onset; temporal profiles and noise.
- **`curves`**: value and advantage curves over camera frames, for a held-out success and failure of each configured task.

Modules: `nstep.py` (the n-step math and chunk phases), `labels.py` (`counts`, `infer`, `labels`),
`report.py` (`analyze`), `curves.py` and `run.py`.
