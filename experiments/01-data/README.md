# 01 Data

Everything the later steps read: the 17-task RoboCasa dataset, the two critic splits, the fixed episode subset of the VLA
experiments and the latent cache. Define `$BADGER` as in [00-environment](../00-environment/README.md).

| Output | Made by | Read by |
|---|---|---|
| `datasets/robocasa/pretrain_atomic/<Task>/{lerobot,lerobot_old}` | download, then (1) | 6, 7 (`lerobot_old`) |
| `datasets/robocasa-atomic-17` (LeRobot v3.0, 4,852 episodes, `meta/episode_outcomes.json`) | (1) | 2 to 5 |
| `datasets/robocasa-atomic-17/meta/critic_split.json` (original split) | (2) | 3, 4 |
| `outputs/groot/subset.json` (150 episodes) | (3) | 5, 6, 7 |
| `datasets/robocasa-atomic-17/meta/critic_split_jepa_critic_1.json` (revised split) | (4) | 2, 5 |
| `datasets/robocasa-atomic-17-vjepa256` (latent cache, 255 GB) | (5) | 2 to 5 |

## 0. Download

Download the RoboCasa365 pre-training data of the 17 atomic tasks (human demonstrations and GR00T N1.5 rollouts, LeRobot
v2.1) into `datasets/robocasa/pretrain_atomic/<Task>/lerobot`, one directory per task (about 20 GB). The 17 tasks are
listed in [configs/data/robocasa_tasks.yaml](../../configs/data/robocasa_tasks.yaml).

## 1. Convert and merge (CPU)

```bash
$BADGER convert-robocasa --source datasets/robocasa/pretrain_atomic --output datasets/robocasa-atomic-17
```

Converts each task to LeRobot v3.0 (keeping the original as `lerobot_old`, which GR00T and the simulator read), merges the
tasks and writes `meta/episode_outcomes.json`: per episode its success, first success frame, source (`human` or
`rollout`), policy, scene and split. Result: 4,852 episodes, 2,456,658 frames, 1,449 failures (all rollouts).

## 2. Original critic split (CPU)

```bash
$BADGER critic-split --root datasets/robocasa-atomic-17
```

Holds out 10% of the `train` episodes as the fixed test set (444 episodes, seed 0, stratified by task, source and
outcome) and writes the train-only state and action quantiles. The 485 `valid` episodes of the dataset are the
validation set. Never regenerate this file after a run has used it; the command refuses to overwrite without `--force`.

## 3. VLA subset (CPU)

```bash
$BADGER groot subset
```

Draws 50 episodes for each of PickPlaceCounterToCabinet, CoffeeSetupMug and OpenDrawer: 5 human successes, 20 successful
rollouts and 25 failed rollouts (seed 0), preferring episodes the original critic split kept out of training. The
150 episodes are the VLA post-training data and the "train" scenes of the simulation evaluation.

## 4. Revised critic split (CPU)

```bash
$BADGER critic-split --root datasets/robocasa-atomic-17 \
  --reserve outputs/groot/subset.json \
  --output datasets/robocasa-atomic-17/meta/critic_split_jepa_critic_1.json
```

Moves the subset's episodes out of critic training (3,923 training episodes become 3,891, and the test set grows from 444 to 476) and recomputes the statistics.
The final critic trains on this split, so the labels it produces for the VLA data are for episodes it never saw.

## 5. Latent cache (GPU, about 255 GB)

```bash
$BADGER encode-latents --config configs/experiments/critic/jepa_state_value.yaml
```

Encodes every clip the critic reads with the frozen V-JEPA 2.1 ViT-B encoder (256 px, three cameras, 4 frames 0.2 s apart,
anchors every 16 frames) into `datasets/robocasa-atomic-17-vjepa256`. Episodes already cached are skipped, so an
interrupted run resumes. The ResNet-18 baseline does not use the cache.
