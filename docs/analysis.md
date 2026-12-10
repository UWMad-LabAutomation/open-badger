# Analysis

Three studies over the 17-task RoboCasa latent cache, in `open_badger.analysis`. Each one has a config in
`configs/analysis/` and a thin script. None of them trains anything or changes a critic, checkpoint, reward or
latent. Helpers shared by all three are in `analysis/common.py`: per-task episode plans, JSON output, plotting,
camera frames and device setup.

| Study | Package | Script | Config | Output |
|---|---|---|---|---|
| Pairwise latent distances | `analysis/distances/` | `scripts/analyze_latent_distances.py` | `distances.yaml` | `outputs/latent_analysis/` |
| Outcome divergence | `analysis/divergence/` | `scripts/analyze_all_episode_divergence.py` | `divergence.yaml` | `outputs/all_episode_divergence/` |
| Offline advantage labels | `analysis/advantages/` | `scripts/generate_advantage_labels.py` | `advantages.yaml` | `outputs/advantage_labels/` |

Plots need matplotlib, which comes with the `analysis` extra of the image (`./container.sh build`). Without it,
the computing stages still run. Output written from docker is root-owned. Every command below uses this prefix:

```bash
D="docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY open-badger:dev"
```

## Latent distances

When do successful and failed trajectories separate in the frozen V-JEPA 2.1 latents?

- **Data.** Training-pool episodes only: the `train` split minus the fixed test split, restricted by the data
  config's `source_filter`. Task set `six` is the original six-task critic selection, taken from the 17-task dataset
  (1,381 training episodes). `all17` is every task (3,923 episodes).
- **Representation.** The whole cached clip, flattened: 3 cameras x 512 tokens x 768 channels = 1,179,648 values.
  There is no pooling, projection or normalization.
- **Distance.** `D[i, j] = mean(|z_i - z_j|)` between all episodes of one task still active at the same frame
  (stride 16).
  - Exact and symmetric, with FP32 accumulation. Self-pairs are excluded.
  - Computed tiled or with `torch.cdist(p=1)`; the `[N, N, d]` tensor is never built.
  - The first 4 x 4 distances of each frame are recomputed in float64. If the relative error exceeds
    `max_relative_error` (1e-5), `method: auto` switches from `cdist` to `tiled`, and the other methods stop.
- **Metrics** (leave-one-episode-out):
  - per observation (`observations.csv`): neighbor outcome fractions for k in 5, 10, 20, 50, nearest
    success and failure distances, and the signed separation `(d_failure - d_success) / (d_failure + d_success)`;
  - per timestep (`timesteps.csv`): distance distributions, kNN AUROC, balanced accuracy, and neighbor agreement
    with its lift over the class prior;
  - per episode (`episodes.csv`): candidate divergence and recovery frames.
- A timestep is `suitable` only with at least `min_per_class` (5) episodes of each outcome. Otherwise its
  discrimination metrics are NaN.
- **Outputs.** `distances/<Task>/t<frame>.npz`, `metrics/<Task>/`, `plots/<Task>/`, `comparisons/<Task>/` (camera
  frames of selected pairs) and `runs/<label>/` (consolidated tables and macro curves). Distances are saved per
  task and frame, so a run resumes at the first missing frame and `all17` reuses the six-task files.

```bash
$D scripts/analyze_latent_distances.py --stage benchmark --tasks OpenCabinet   # time one frame, both methods
$D scripts/analyze_latent_distances.py                                         # six tasks: distances, metrics, plots, W&B
$D scripts/analyze_latent_distances.py --task-set all17
$D scripts/analyze_latent_distances.py --stage metrics                         # tables and plots from saved distances
```

Other flags: `--tasks`, `--device`, `--method cdist|tiled|auto`, `--timestep`, `--no-plots`, `--no-comparisons`,
`--no-wandb`. On the GPU, `cdist` takes 0.30 s per frame for the largest case (231 episodes), with a relative
error of 7.8e-8. The distances of all 17 tasks take about 90 s.

Episodes come from different kitchens and nothing is normalized, so scene differences can swamp outcome
differences. Records carry `layout_id` and `style_id`; the divergence study restricts pairs by layout.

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

Stages: `verify`, `benchmark`, `visual`, `state`, `joint`, `cohort`, `temporal`, `reference`, `plots` and
`report`. Each one resumes from its saved files. `verify` checks that the `train` set reproduces the earlier
six-task audit in `outputs/token_divergence`.

```bash
$D scripts/analyze_all_episode_divergence.py                    # every configured stage
$D scripts/analyze_all_episode_divergence.py --stage plots report
$D scripts/analyze_all_episode_divergence.py --tasks OpenDrawer --frames 0 16 32   # smoke run
```

Output per set: `<set>/{visual,state,joint}/<task>/tNNNNN.npz`, `<set>/temporal/*.csv`, `<set>/reference/` and
`<set>/plots/`. Shared files: `cohort/`, `report/`, `episodes.json` and `verify.json`.

## Offline advantage labels

Scores every anchor chunk of every episode with a state-value critic and an action-conditioned one, for
advantage-conditioned VLA post-training.

- **`counts`** (no critic): episodes and chunks per task, split, source and outcome.
- **`infer`** (GPU): the values of every anchor.
  - The action-free critic gives `V(s)` directly.
  - The action-conditioned critic gives `Q(s, a)` with the recorded chunk. Its `V(s)` is the mean of Q over
    `marginalization.samples` recorded chunks of other episodes of the same task, drawn from any frame (`_any`)
    or from the nearest anchor frame (`_frame`).
- **`labels`**: `A(t) = R + V(t+n) - V(t)` with `n = advantage.n_step`, terminal rewards and zero terminal values.
  Each chunk also gets its divergence phase and its loss weight (`chunk_weights`: before, crossing, after or no
  onset). Written to `advantage_labels.parquet` with the split.
- **`analyze`**:
  - distributions of train against held-out advantages (memorization);
  - value quality and outcome separation after the onset;
  - temporal profiles, noise, and agreement between critics.
- **`curves`**: value and advantage curves over camera frames, for a held-out success and failure of each
  configured task.

```bash
$D scripts/generate_advantage_labels.py --stages counts
$D scripts/generate_advantage_labels.py --stages infer labels analyze curves
```

Modules: `nstep.py` (the n-step math, chunk phases and the action pool), `labels.py` (`counts`, `infer`, `labels`),
`report.py` (`analyze`), `curves.py` and `run.py`.
