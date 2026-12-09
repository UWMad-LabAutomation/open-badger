# Latent distance analysis: when do successful and failed trajectories separate?

`scripts/analyze_latent_distances.py` (config `configs/analysis/latent_distances.yaml`) measures, task by task and
frame by frame, how distinguishable successful and failed episodes are in the frozen V-JEPA 2.1 latent cache. It
only reads the cache. It changes no critic, checkpoint, reward or latent.

## What is computed

- **Data.** Training-pool episodes only (the dataset's `train` split minus the fixed test split; validation episodes
  are not used) that pass the data config's `source_filter` (human demonstrations are excluded; the episode counts
  below were measured before that filter). The default task set `six` is the original six-task critic selection (`CoffeeSetupMug`,
  `OpenCabinet`, `OpenDrawer`, `PickPlaceCounterToCabinet`, `PickPlaceDrawerToCounter`, `TurnOnSinkFaucet`; the
  list removed from the critic config in commit bf1ac70). Those tasks are taken from the current 17-task dataset
  (1,381 training episodes), because the 256 px cache only exists for it. The old 6-task dataset used other episodes.
  `all17` is every task (3,923 episodes).
- **Representation.** The whole cached clip: 3 cameras x 512 tokens (2 temporal x 256 spatial) x 768 channels =
  1,179,648 values, flattened. No pooling, PCA, projection or normalization.
- **Distance.** `D[i, j] = mean(|z_i - z_j|)` (L1 divided by the number of elements) between all episodes of one task
  that are still active at the same absolute frame (stride 16; successful episodes end at their first success, so
  they drop out earlier). Exact and symmetric, FP32 accumulation, self-pairs excluded (NaN diagonal). Tiled or
  `torch.cdist(p=1)`; the `[N, N, d]` tensor is never built.
- **Exactness guard.** The first 4 x 4 distances of every frame are recomputed in float64. If the relative error
  exceeds `distance.max_relative_error` (1e-5), `method: auto` switches from `cdist` to `tiled` and any other
  method stops the run. This matters: on CPU `torch.cdist(p=1)` was off by 1.7e-4 relative while the tiled path was
  off by 3.6e-7. Which one is exact on your GPU is decided by the benchmark.

## Metrics

Outcomes: 1 = success, 0 = failure. The query is never its own neighbor (leave-one-episode-out).

- **Per observation** (`metrics/<task>/observations.csv`): outcome of the nearest neighbor; success and failure
  fraction, entropy and agreement with the query's own outcome for k in 5, 10, 20, 50; distances to the nearest
  successful and failed episode; mean distance to the 5, 10, 20 nearest of each class; nearest same- and
  opposite-outcome distance; ratio of mean success to mean failure distance; signed separation
  `(d_failure - d_success) / (d_failure + d_success + eps)` for k = 1, 5, 10, 20 (positive: nearer successes).
  Anything that needs more neighbors of a class than exist is NaN, never substituted; `n_success_others` and
  `n_failure_others` say how many existed.
- **Per timestep** (`timesteps.csv`): active counts and shares, pair counts, mean, median, std and percentiles of
  success-success, failure-failure and success-failure distances, the between/within ratio, leave-one-out kNN
  failure-fraction AUROC, balanced accuracy (majority vote, ties go to the nearest neighbor) with per-class recall,
  a prior-corrected balanced accuracy, neighbor agreement and its lift over the class prior, mean entropy for
  successful and failed queries, and the AUROC of the signed separation score.
- **Changing outcome proportions.** A timestep is `suitable` only with at least `metrics.min_per_class` (5) episodes of
  each outcome; otherwise discrimination metrics are NaN and the timestep is shaded in the plots. AUROC and
  balanced accuracy do not reward a high success share; raw agreement does, so the lift over the timestep's own class
  prior is reported next to it.
- **Per episode** (`episodes.csv`): a candidate *divergence* is the first of `sustained_steps` (3) consecutive
  timesteps whose separation is at most `-threshold` (0.05); a *recovery* is a later run of that many steps at or
  above `+threshold`; also initial separation, time from divergence to episode end, and a second detector on the
  neighbor failure fraction. Successful episodes get the same statistics, so their rate is the null baseline. These
  are candidates to verify in the comparison figures, not detected failures.
- **Summaries.** `metrics/<task>/summary.json`, and under `runs/<label>/`: `tasks.csv`, `timesteps_all.csv`,
  `episodes_all.csv`, `macro_timesteps.csv` (mean over tasks that are suitable at that frame, with `n_tasks_valid`)
  and `summary.json` (per task plus macro mean). The big per-observation tables stay per task.

## Outputs

```text
outputs/latent_analysis/
  distances/<Task>/t<frame>.npz   distances, episodes, success, task, task_id, timestep, num_elements (shared by all task sets)
  metrics/<Task>/                 observations.csv, timesteps.csv, episodes.csv, summary.json
  plots/<Task>/                   01 heatmaps ... 10 same-vs-opposite nearest distance
  comparisons/<Task>/             camera-frame figures and selected.json
  runs/<label>/                   consolidated CSV/JSON and the macro plot
  benchmark.json
```

Plots per task: distance heatmaps (successes then failures) at representative frames, pairwise distance
distributions over time, neighbor success fraction and neighbor entropy by query outcome, AUROC and balanced
accuracy, active episode counts, signed separation, individual traces of all of these, the divergence
distribution, and same- versus opposite-outcome nearest distance. Bands are 95% CIs of the mean (or IQR and 5-95%
for distance distributions); means with fewer than `plots.min_episodes` episodes are hidden and a count panel
shows how many episodes contribute. Comparison figures show real camera frames: opposite-outcome pairs with
nearly identical latents, failed episodes before/at/after a candidate divergence beside their nearest successful
episode, failed episodes that stay close to successes, and failed episodes that separate strongly.

Distances are saved per (task, frame), so `all17` after `six` only computes the other 11 tasks, and an interrupted
run resumes at the first missing frame (a distance file for different episodes than the current selection stops
the run instead of being reused).

## Commands

`matplotlib` is not in the current image: rebuild once (`./container.sh build`, it is the new `analysis` extra). The
distance stage and tables need no matplotlib; plots do. Output files from docker are root-owned.

```bash
A="docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface -e WANDB_API_KEY \
  open-badger:dev scripts/analyze_latent_distances.py"

$A --stage benchmark --tasks OpenCabinet          # 1. one frame (most active), both methods, GPU memory, storage
$A                                                # 2. six tasks: distances, metrics, plots, W&B
$A --task-set all17                               # 3. all 17 (reuses saved six-task distances)
$A --tasks OpenDrawer                             # 4. one task (or several: --tasks A B)
$A --stage metrics                                # 5. metrics, plots, W&B again from saved distances only
```

Flags: `--stage benchmark|distances|metrics|all`, `--task-set`, `--tasks`, `--device`, `--method cdist|tiled|auto`,
`--timestep` (benchmark), `--no-plots`, `--no-comparisons`, `--no-wandb`. Metric regeneration changes nothing
about distances: edit `metrics`, `divergence` or `plots` in the YAML and re-run `--stage metrics`. W&B gets a
separate run (`latent-distances-<label>`, group `latent_analysis`, job type `latent_analysis`) with per-task and
macro curves, a task summary table and the plots.

## Cost

Measured by `--stage benchmark --tasks OpenCabinet` on the GPU (frame 0, 231 episodes, the largest case):

| | `cdist` | `tiled` |
|---|---|---|
| Time per frame | 0.30 s (89.6k pairs/s) | 0.80 s (33.1k pairs/s) |
| Peak GPU memory | 1.52 GiB | 2.02 GiB |
| Relative error vs float64 | 7.8e-8 | 2.8e-7 |

Both pass the 1e-5 exactness limit on the GPU, so `method: auto` keeps `cdist`. Reading the 231 clips (0.54 GiB)
took 0.077 s (6.6 GiB/s, one frame, so a sustained rate may be lower).

| | six tasks | all 17 |
|---|---|---|
| Timesteps / observations | 283 / 37,323 | 722 / 93,547 |
| Latents read from the cache | 82 GiB | 206 GiB |
| Distinct pairs / element operations | 3.06 M / 3.6e12 | 7.75 M / 9.1e12 |
| Estimated distance time (compute bound, reads overlapped) | about 35 s | about 90 s |
| Distance matrices on disk | 23.5 MB | 59.5 MB |
| `observations.csv` (580 to 730 B per row) | 22 to 27 MB | 54 to 68 MB |

The time estimate covers distances only. Writing the matrices, metrics, plots, comparison figures (video decoding)
and W&B uploads add to it and were not measured.

## Reading the results

Distances are between episodes in different kitchens (the dataset has many layouts and styles), and nothing is
normalized, so scene differences can swamp outcome differences. The first single-task smoke check (TurnOnSinkFaucet,
8 frames, not an analysis result) already showed near-chance separability, and the "nearly identical" latent pairs
were different kitchens. Records carry `layout_id` and `style_id`, so a same-layout comparison would be the natural
follow-up; it is not implemented here.

# Token-level, robot-state and joint divergence

`scripts/analyze_token_divergence.py` (config `configs/analysis/token_divergence.yaml`) asks which V-JEPA tokens and
which robot-state dimensions differ between successful and failed GR00T rollouts of the same task at the same
absolute frame, and when. It reads the same cache, changes no critic, checkpoint or reward, and refuses to run
unless the job's data config has a `source_filter` (human demonstrations excluded). Training-pool episodes only.

## What is computed

- **Visual, per token.** The 1,536 tokens (3 cameras x 2 tubelets x 16 x 16) are analysed separately; the distance
  between two episodes at a token is the mean over its 768 channels of `|z_i - z_j|`. A tubelet covers two of the
  four frames of a cached clip; frames before the episode start repeat frame 0.
- **Statistics per token and timestep.** Success-success, failure-failure and success-failure mean distances (FP64
  aggregation), `rel_div = (SF - within) / within` with `within` the equal-weight mean of SS and FF, a leave-one-out
  distance-discriminant AUROC and k-nearest-neighbour AUROC (k = 1, 10) with neighbour composition. That AUROC sits
  slightly below 0.5 under the null, so compare against the saved permutation null, not 0.5.
- **Noise floors.** Episode bootstrap (SE, CI), 1,000 whole-episode outcome-label permutations (200 for kNN) that reuse
  the same keys at every timestep, max-|z| family-wise control per timestep and task-wide, 4 random split halves,
  20 matched-size subsamples, and a same-layout restriction (`scene_key: layout`; layout + style leaves almost no
  success/failure pairs). A timestep needs at least 6 successes and 6 failures (`min_per_class`).
- **Robot state** (16-D: base position and rotation, end-effector pose relative to base, gripper; no joint angles in
  this data): every dimension, groups, naive and scale-normalised vectors, and motion over 4, 16, 32 and 64 frames
  (undefined before that many frames).
- **Joint.** `d = alpha * d_visual / scale + (1 - alpha) * d_state / scale` for alpha in 0, .25, .5, .75, 1, with all
  tokens (`complete`) and with the 64 tokens chosen on half A and evaluated on disjoint half B (`informative`).
- **Temporal** tables: first reliable and first sustained (3 consecutive eligible timesteps) frame, peak, retention
  and recovery per token, state channel and joint channel, plus cross-task token consistency.

## Commands

Stages: `benchmark`, `precision`, `visual` (GPU, reads the cache), `state`, `select`, `informative` (GPU), `joint`,
`temporal`, `plots` (needs matplotlib); each resumes from its saved files. The default task set is the six original
tasks; `--task-set all17` runs all of them.

```bash
A="docker run --rm --runtime=nvidia --memory=18g --memory-swap=18g --shm-size=4g --entrypoint python \
  -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger \
  -e HF_HOME=/workspace/open-badger/.cache/huggingface \
  open-badger:dev scripts/analyze_token_divergence.py"

$A                         # six tasks, every stage
$A --task-set all17        # all 17 tasks
$A --stage plots           # figures again from saved statistics
```

Output is `outputs/token_divergence/` (root-owned when written from docker): `visual/<task>/tNNNNN.npz` (per-token
arrays at each timestep), `state/`, `selection/`, `informative/`, `joint/`, `temporal/*.csv`, `plots/`. Plots are
skipped with an error until matplotlib is installed in the image (`./container.sh build`).

## Six-task result (training-pool GR00T rollouts, about 145 episodes per task)

- Single tokens are weak: token-averaged AUROC 0.49 to 0.54 against a null of about 0.48. All tokens combined reach
  0.58 to 0.73 and beat state alone (0.58 to 0.69) in five tasks; TurnOnSinkFaucet ties.
- Task-wide significant tokens: PickPlaceCounterToCabinet 98 (45 sustained), CoffeeSetupMug 64 (20), OpenDrawer 18
  (0), PickPlaceDrawerToCounter 6 (1), OpenCabinet 0, TurnOnSinkFaucet 0. Sustained ones are mostly in the wrist
  camera (`robot0_eye_in_hand`), onset around frames 96 to 160. Frames 0 to 32 are at the null.
- Tokens chosen on one half rarely generalise to the other half. Layout and task-progress confounds are not
  separated. The `precision` and `benchmark` stages were not saved for this run.

