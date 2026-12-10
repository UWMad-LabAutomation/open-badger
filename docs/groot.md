# GR00T N1.5 post-training: SL, RECAP and RECAP+

Three post-training objectives on one shared pipeline, all initialized from the official RoboCasa365 PretrainAll
checkpoint, on three tasks: PickPlaceCounterToCabinet (divergence onset frame 32), CoffeeSetupMug (128) and
OpenDrawer (224). Code: `src/open_badger/groot/`. Config: `configs/training/vla/groot.yaml`. Image:
`tools/docker/Dockerfile.groot`.

## Run order

```bash
# 1. Fixed episode subset (CPU, seconds). Writes outputs/groot/subset.json.
badger groot subset

# 2. Advantages of the final uniform V(s) critic (GPU, critic image, under 16 GB). See "Advantage labels".
badger analyze advantages --config <advantages config> --stages infer labels

# 3. Threshold candidates per task, from the subset's real advantages (CPU).
badger groot thresholds
#    -> fill labels.epsilon in configs/training/vla/groot.yaml

# 4. In the GR00T image. Audit first, then a 3-update smoke run, then the three runs.
docker build -f tools/docker/Dockerfile.groot -t open-badger:groot .
badger groot train --mode recap_plus --audit-only
badger groot train --mode recap_plus --max-steps 3 --output-dir /tmp/smoke
badger groot train --mode sl         --wandb
badger groot train --mode recap      --wandb
badger groot train --mode recap_plus --wandb
```

`--resume` continues from the latest checkpoint of the output directory (`outputs/groot/<mode>/`).

## Model and trainable parameters

The official `robocasa-benchmark/Isaac-GR00T` fork (commit `9d7d7a9`), `GR00T_N1_5`, `panda_omron` data config, embodiment
`new_embodiment`, 16-step action horizon. Loaded with `tune_llm=False, tune_visual=False, tune_projector=True,
tune_diffusion_model=True`; no LoRA; bf16 autocast over fp32 weights (as in the official trainer). `check_trainable`
fails the run unless exactly the backbone is frozen.

Counts from the checkpoint's safetensors headers (`--audit-only` prints the same from the instantiated model):

| Module | Parameters | State |
|---|---:|---|
| `backbone.eagle_model.language_model` (12 Qwen3 layers) | 1,225.3 M | frozen |
| `backbone.eagle_model.vision_model` (SigLIP2) | 427.7 M | frozen |
| `backbone.eagle_model.mlp1` | 2.4 M | frozen |
| `action_head.model` (16-layer flow-matching DiT) | 550.4 M | trainable |
| `action_head.action_encoder` | 228.2 M | trainable |
| `action_head.vl_self_attention` (4 layers) + `vlln` | 201.4 M | trainable |
| `action_head.state_encoder` | 52.5 M | trainable |
| `action_head.action_decoder` | 34.6 M | trainable |
| `action_head.position_embedding`, `future_tokens` | 1.6 M | trainable |
| **Frozen** | **1,655.4 M** | |
| **Trainable** | **1,068.8 M** | |

`vl_self_attention` (201 M) is part of the action head and always trains in the official recipe, so it trains here
too. Freezing it would leave 867 M trainable.

Normalization is the checkpoint's: `experiment_cfg/metadata.json` supplies the statistics (the official loader would
recompute them from the dataset and write `meta/stats.json` into it), and each output checkpoint carries the same
`experiment_cfg/` so evaluation normalizes identically.

## Objectives

The loss of `FlowmatchingActionHead.forward`, one sample at a time: `t = (0.999 - Beta(1.5, 1)) / 0.999`,
`x_t = (1 - t) noise + t a`, target velocity `a - noise`, squared error times `action_mask`, divided by the batch's total
mask. With `e_i` the masked squared error summed over sample `i` and `M = sum(mask)`:

    L_SL      = sum_i e_i / M                                  identical to the official loss
    L_RECAP   = sum_i e_i / M + alpha * sum_i e^c_i / M
    L_RECAP+  = sum_i e_i / M + alpha * sum_i w_i e^c_i / M

`e^c` is the same sample with the advantage indicator in the prompt. Both branches share the noise and the timestep.
`w = 1` makes RECAP+ equal RECAP; the raw advantages, labels and `alpha` are the same objects in both. `w = 0.25` when the
whole 16-step chunk ends before the task's onset, otherwise 1 (crossing, after, or no onset).

**Checked against the official code** (`tests/groot/`, 39 tests): the SL loss and the per-sample error equal the
official `FlowmatchingActionHead` forward value for value under identical seeds (tiny official head, dropout on, masked
actions); the mask normalization, masking, branch sharing, weights, and the RECAP = RECAP+ at `w = 1` identity;
trainable parameters; the data pipeline on real episodes. The forward through the real Eagle backbone has not been run
(no GPU used): the smoke run above does that.

### Advantage conditioning, against the RECAP paper

pi*0.6 (arXiv 2511.14759, section V-B and appendix) feeds the indicator as text: "Advantage: positive" or "Advantage:
negative" after the task prompt, before the actions. The same here: the instruction in GR00T's chat prompt becomes
`<instruction>\nAdvantage: positive` and the frozen Eagle backbone embeds it (817 tokens instead of 813). The frozen
language model cannot adapt to the new tokens; only the action head learns to read them through its cross-attention.
That is the main risk: if the indicator barely changes the layer-12 features, the conditioned branch learns little. The
logged `objective/fm_conditioned` against `objective/fm_unconditional` shows it early.

Differences from the paper, by your specification: the paper trains one model with the indicator dropped 30% of the time
(which "effectively replaces the loss multiplier alpha"); here both branches run on every sample and `alpha` is explicit.
At inference both policies get "Advantage: positive" and need no critic. The paper sets epsilon so that about 30% of
pre-training data and about 40% of fine-tuning rollouts are positive, and fixes the indicator to True for
demonstrations; both are reflected below.

## Dataset and controls

`badger groot subset` draws 30 episodes per task: 15 successes (7 human demonstrations, 8 successful rollouts) and 15
failed rollouts. Tiers in order: critic `test`, critic `valid`, critic `train` only to fill gaps (seeded shuffle within a tier).

| | Result |
|---|---|
| Episodes | 90 (69 test tier, 20 valid, 1 train: OpenDrawer ran out of unseen failures) |
| Rollout policies | PretrainAll 19, Posttrain30 15, MTPretrainHuman 15, Posttrain100 9, Posttrain10 6, TargetOnly100 5 |
| Samples | One per critic anchor (every 16th frame up to the labeled length): **2,717** for RECAP and RECAP+ (73% from failures, which run to the horizon), **737** for SL |

Samples are the critic's anchors because advantages exist only there. SL trains on the 15 successes per task, RECAP and
RECAP+ on all 30. SL therefore sees each of its samples about 3.7 times as often as RECAP for the same number of updates.

**Human demonstrations are always labeled positive**, in RECAP and RECAP+ alike (`labels.human: positive`). They still
receive their divergence weight, so only the weighting differs between the two.

Identical across the three runs: checkpoint, trainable parameters, optimizer, schedule, effective batch, updates, seed,
preprocessing. The data differ only as stated (SL: successes only).

## Advantage labels and thresholds

`A(t) = R(t:t+16) + V(t+16) - V(t)` with the existing terminal handling, in return units (one return bin is 10.5).
`labels.epsilon` has no default: training refuses to start with a null threshold.

`badger groot thresholds` prints, for the subset only, advantage quantiles per task and source, and for each candidate
positive fraction (30%, 40%, 50% of rollout chunks) the epsilon with the share of positive chunks among successful
episodes, failed episodes and chunks before and after the onset. **The advantage table does not exist yet**:
`outputs/advantage_labels/` holds only `counts.csv` and `episodes.csv`. Proposal once it does: start from the paper's
40% for fine-tuning rollouts, check that failed episodes are mostly negative after the onset, and pick the candidate
where that gap is widest.

`configs/analysis/advantages.yaml` currently points at the divergence-weighted critic plus the A_100 Q critic. For the final
uniform critic it needs `job: configs/training/critics/latent/state_value.yaml` and a single `state_value` critic with
`checkpoint: outputs/checkpoints/state-value-uniform/vjepa_predictive_q_critic/local/full_finetune/best`. The groot loader
reads `value_source: state_value` and checks the onsets against the table.

## Training setup (proposal)

| | Value | Reason |
|---|---|---|
| Effective batch | 128 = 8 x 16 | Official recipe; micro-batch 8 keeps two branches inside 48 GB |
| Learning rate | 1e-5, cosine, 5% warmup | Official fine-tuning is 3e-5 over 60k updates; ours has ~100x fewer samples |
| Updates | 1,000 | About 47 epochs of RECAP data, 174 of SL. Each run takes the same number |
| Optimizer | AdamW (0.95, 0.999), eps 1e-8, wd 1e-5, clip 1.0 | Official |
| Seed | 42 | |
| Checkpoints | every 250 updates, last 2 kept, optimizer included | Resume; about 20 GB each |

Memory on the L40S (estimate, not measured): fp32 weights, gradients and Adam states of the action head about 17 GB, the
frozen backbone about 6.6 GB, activations for 8 samples x 2 branches x 813 tokens about 10 GB. `gpu_peak_gb` is logged;
raise `micro_batch_size` to 16 if the smoke run leaves headroom.

Compute (estimate from FLOP counts at about 40% utilization, not measured): about 2.7 TFLOP of frozen-backbone forward and
3 TFLOP of action-head forward and backward per sample and branch, so about 10 s per update for SL and 21 s for RECAP
and RECAP+, or 3 h plus 2 x 6 h, about 15 GPU-hours for the three runs; allow up to 25. At roughly $2 per L40S hour
(check the current price) that is $30 to $50. Time 20 updates in the smoke run before committing. Disk: about 60 GB per
run of checkpoints plus 2 GB of data; use at least 200 GB.

**Caching the frozen VLM embeddings: not worth it, and not semantics-preserving.** The backbone is frozen, but the
official pipeline applies random crop and colour jitter to each sample, so cached embeddings would remove the
augmentation. Each embedding is 813 x 2048 values (3.3 MB in bf16); with an unconditional, positive and negative
variant that is about 27 GB for 2,717 samples. Fixing the augmentation would also change the SL control. Not implemented.

Logging: W&B with the loss, `objective/fm_unconditional`, `fm_conditioned`, `fm_conditioned_weighted`, `mean_weight`,
`positive_fraction` and `gpu_peak_gb`; `resolved_config.json` (full config, checkpoint index and metadata digests,
parameter report, episode and label summary), `subset.json` and `samples.csv` are written to the run directory and the
resolved config is also pushed to W&B.

## Simulation evaluation plan (not executed)

Four policies: the PretrainAll checkpoint, SL, RECAP, RECAP+; three tasks; 30 rollouts per task per policy, 360
rollouts. Official RoboCasa365 environments and evaluation code, with the changes under "Protocol".

### What the original data used (`extras/dataset_meta.json`, `ep_meta.json`)

| | |
|---|---|
| Collection | 2025-08-19, `env_version` 0.5.1, robosuite 1.5.2, MuJoCo 3.3.1 |
| Robot, controller | `PandaOmron`, `HYBRID_MOBILE_BASE`: right arm `OSC_POSE` (delta, base frame, kp 150, limits +-0.05 m / +-0.5 rad), torso `JOINT_POSITION`, base `JOINT_VELOCITY`, gripper `GRIP`; 20 Hz |
| Cameras | `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`, 256 x 256 |
| Scenes | `layout_ids=-2, style_ids=-2, obj_instance_split="pretrain"`: layouts and styles 11 to 60 (50 each) |
| Per episode | layout, style, object configs, fixtures, textures, robot base pose, camera configs, MuJoCo model XML, states |
| Rollouts | six GR00T N1.5 variants, 30 per task each, `ignore_done=True` at the per-task horizon (HF card) |

### Official benchmark

RoboCasa 1.0.1, robosuite >= 1.5.2 (master), MuJoCo 3.3.1, numpy 2.2.5 (asserted at import). `run_eval.py`: GR00T
server plus `SimulationInferenceClient`, `gym.make("robocasa/<Task>", split=..., enable_render=True)`, 16 action steps per
chunk executed open loop, 4 denoising steps, 50 episodes and 5 parallel environments by default. Horizons in env steps:
PickPlaceCounterToCabinet 750, CoffeeSetupMug 600, OpenDrawer 750. Success is `env._check_success()` at any step; the
episode ends only at the horizon (`ignore_done=True`).
Observations: three 256 x 256 images, 16-dim state (base position and quaternion, end-effector position and quaternion
relative to the base, gripper qpos); actions 12-dim (end-effector position 3, axis-angle rotation 3, gripper 1, base
motion 4, control mode 1), min-max normalized.

### Protocol

1. **Scenes.** `split="pretrain"`, matching our data and its 50 layouts and styles. The official benchmark reports
   `target` (layouts and styles 1 to 10, target object instances); run it as a second table only if time allows.
2. **Paired fresh seeds.** The official client does not seed. `RoboCasaGymEnv.reset(seed=s)` replaces the environment's
   RNG, so one seed list per task (30 seeds, offset well away from anything in the data, which records no seeds) is
   reused for every policy. First check that two resets with one seed give identical first observations (hash), and that
   `AsyncVectorEnv` auto-resets do not reuse an unseeded RNG: use one environment worker per fixed slice of seeds with an
   explicit `reset(seed=...)` per episode, not the vector environment's auto-reset.
3. **Execution.** Policy server in the GR00T image, simulator client in a RoboCasa image (numpy 2.2.5 here against 1.26 in
   the GR00T image), connected by the official ZMQ server. 16-step chunks, 4 denoising steps, horizons above, official
   success check. Stopping at first success gives the same success rate and saves time; record `first_success_step`
   either way.
4. **Policies.** Identical inference code; RECAP and RECAP+ get "Advantage: positive" in the prompt, the other two the
   plain instruction.

### Reporting

Per task and policy: success rate with a Wilson 95% interval, mean steps to first success and episode length. Macro
average over the three tasks (equal task weight) with a stratified bootstrap interval. Between policies use the shared
seeds: paired differences with a paired bootstrap, McNemar counts per task. With 30 episodes per task a Wilson interval is
about +-17 points at 50% success (+-10 for the 90-episode macro average): only differences of 20 points or more are
detectable per task. 60 per task would halve the variance.

### Compute

Unmeasured estimates. Per episode, about 600 to 750 simulation steps at an assumed 10 to 30 steps per second per
environment with three 256 x 256 renders, plus about 40 policy calls of 0.1 to 0.3 s: 1 to 2 minutes for a failure. 90
episodes per policy with 5 parallel environments is 20 to 40 minutes, so 4 policies take 2 to 3 h with environment
creation and model loading: a g6e.2xlarge-class instance (L40S, 8 vCPU) for about $10 or less. Run one episode first to
measure steps per second. Training: 15 to 25 GPU-hours (above). Total: roughly $40 to $60.

### What prevents a claim of exact reproduction

1. The data were collected under RoboCasa 0.5.1 (per `dataset_meta.json`); the benchmark is 1.0.1. The HF card says the
   rollouts ran at the "v1.0.1 per-task horizon", which conflicts with the 0.5.1 metadata. Unresolved.
2. `dataset_meta.json` disagrees with itself on `translucent_robot` (true in `env_info`, false in `env_kwargs`); the
   benchmark default is false. That changes the rendered images.
3. The official evaluation uses the `target` split; our data and primary evaluation use `pretrain`.
4. The official client does not seed and never stops at success; ours seeds and may stop at success.
5. Our checkpoints freeze the vision encoder; the official post-training trains it. They train on 30 episodes per task, not the
   official target sets, so none of them reproduces an official number.
6. 30 episodes per task, not the official 50.
7. robosuite is master and not tied to the dataset's 1.5.2.
8. The rollouts come from six variants including target-only and post-trained policies, not from PretrainAll alone.
