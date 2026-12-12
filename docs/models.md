# Models

Every model is a `Model` (`src/open_badger/models/base.py`) registered in `ModelRegistry` under its family name. A
job's `model.name` selects it. Names are case-insensitive and ignore `-` and `_`. The names before the refactor are
listed in [changes.md](changes.md); they are no longer registered.

| Name | Class | Module |
|---|---|---|
| `molmoact2` | `MolmoAct2` | `models/vla/molmoact2.py` |
| `recap_critic` | `RECAPCritic` | `models/critics/recap.py` |
| `dinov2_image_critic` | `DINOv2ImageCritic` | `models/critics/image.py` |
| `vjepa_image_critic` | `VJEPAImageCritic` | `models/critics/image.py` |
| `resnet18_image_critic` | `ResNet18ImageCritic` | `models/critics/resnet.py` |
| `latent_critic` | `LatentCritic` | `models/critics/latent.py` |
| `factorized_latent_critic` | `FactorizedLatentCritic` | `models/critics/latent.py` |

The default checkpoint path is keyed by the model name, for example `.../latent_critic/local/full_finetune/`.

A model implements `preprocess_batch`, `training_step` (loss and scalar metrics), `evaluation_step`, the parameter
groups of its fine-tuning strategy, and the save and load of its trainable state. Critics share `ValueCritic`
(`models/critics/base.py`): the return-bin grid, the value head and the validation metrics. The transformer pieces
of the latent critics (`Attention`, `SwiGLU`, `Block`) are in `models/critics/layers.py`. V-JEPA 2.1 loading and
clip encoding are in `models/vjepa.py`.

## Return conventions

These are used by every critic. Do not change them silently.

- Every step costs `value.step_penalty` (1.0). A failed episode adds `value.failure_penalty` at its last labeled
  frame. Returns are undiscounted. For labeled length `T` and frame `t`:
  `G_t = -step_penalty * (T - 1 - t) - failure_penalty * [failed]`.
- The last labeled frame has zero steps remaining. Its return is 0 for a success and `-failure_penalty` for a
  failure.
- A successful episode is labeled only up to its first success frame, inclusive (`first_success_frame` in
  `meta/episode_outcomes.json`). Failed episodes keep every frame.
- Returns are binned uniformly over `[-(max_episode_length * step_penalty + failure_penalty), 0]` into
  `value.num_bins` (201) classes, rounded to the nearest bin. **Class 0 is the best return.** An episode longer than
  `value.max_episode_length` raises an error instead of being clamped.
- `ReturnConfig.max_episode_length` sizes the bin grid. Changing it changes the targets and the checkpoint identity.
- Code: `data/returns.py` (`ReturnConfig`, `episode_returns`, `returns_to_classes`, `classes_to_returns`,
  `ground_truth_return`, `reconstruct_return`, `ReturnLabeledDataset`).

## MolmoAct2 (VLA)

The adapter uses LeRobot's official MolmoAct2 preprocessing: normalization, camera and text inputs, and action
formatting. Observation history is retrieved by the loader, but the pinned policy reads one frame, so MolmoAct2
rejects `observation_history_steps > 1`.

Fine-tuning strategies:

- `--strategy lora`: LoRA adapters on the transformer and vision-backbone target layers, plus the action expert.
- `--strategy full_finetune`: every parameter, vision backbone included. `freeze_embedding: true` keeps the input
  embeddings frozen.
- `--action-expert-only`: trains only the action expert, whichever strategy is selected.
- `--gradient-checkpointing` / `--no-gradient-checkpointing` override the strategy's activation checkpointing.

`language_learning_rate`, `vision_learning_rate`, `connector_learning_rate` and `action_expert_learning_rate` apply
to their own parameter groups. There is no option to train everything except the vision encoder.

Padded action steps: near an episode end, `action_is_pad` marks chunk steps past the last frame. The pinned LeRobot
processor resets that mask to all-false. Open Badger restores it, so padded steps are excluded from the
flow-matching loss and from action-expert attention. To reproduce the upstream behavior, set
`finetuning.mask_action_horizon_padding: false`.

## RECAP critic (Qwen3.5-2B)

`recap_critic` is a Qwen3.5-2B vision-language backbone with a linear head over 201 return classes, trained with
cross-entropy on the observed return class. The return settings are in `configs/models/vla/qwen3.5-2b.yaml` and are
recorded in checkpoints.

The robot state and the action chunk are written into the prompt as text. They are quantized to
`input.num_levels` integers over the dataset's q01..q99, and padded steps read `pad`. With
`input.use_actions: true` the critic is a Monte Carlo action value `Q(o, a)` of the behavior policy over the
`action_horizon` actions starting at each frame. It is not Q-learning: returns are never bootstrapped. With
`input.use_actions: false` and `action_horizon: 0` it is the state value `V(o)`. `input.use_state` toggles the
state.

Strategies: `lora` (default; adapters on the language model, vision tower and projector frozen, value head fully
trained, and checkpoints hold only those tensors), `full_finetune`, and `head_only`.

## Image critics

`dinov2_image_critic` and `vjepa_image_critic` share `ImageCritic`. They read pixels directly.

- Each camera's frame is encoded to one pooled vector: DINOv2 uses its class token concatenated with the mean
  patch token, and V-JEPA uses the mean patch token of a one-frame clip.
- The camera vectors are concatenated, and a linear value head predicts the return class.
- Robot state, actions and task text are not inputs.
- Strategies: `full` trains the encoder and the head; `head` freezes the encoder.

The V-JEPA variant is `image` in `configs/models/critics/vjepa2.1-vitb.yaml` (about 80M parameters).

## ResNet-18 critic

`resnet18_image_critic` (`ResNet18ImageCritic`, `models/critics/resnet.py`) is verl-vla's RECAP value network on the
`ImageCritic` base. It is the single-frame baseline for the latent critic.

- One ImageNet ResNet-18 (`microsoft/resnet-18`, 224 px, plain bilinear resize) is shared by every camera. Each camera
  is encoded on its own call, so BatchNorm statistics are per camera, to a 512-d pooled feature.
- The camera features and the raw robot state go through `Linear(256) -> LayerNorm -> GELU` and one linear layer to
  the return classes. The task is not an input, and there is no state history or action chunk.
- The loss, return classes and validation metrics are the shared critic's. Evaluation also reports the per-phase
  errors, so the critic is scored by `badger evaluate value` exactly like the latent critic.
- Optimizer settings are verl-vla's: AdamW at 1e-4, weight decay 0.01, gradient clip 1.0, constant rate, bf16 autocast.
  `full_finetune` trains the whole network and `head_only` freezes the ResNet.
- Its data is `AnchorFrameDataset` (`data/anchors.py`): the anchor frames of the latent critic as camera frames plus
  state, selected by `data.anchors.stride` in place of `data.latents`.

`configs/training/critics/image/resnet18.yaml` trains it under the conditions of the `jepa-critic-1` run: the same
episodes, split, anchors, return setup, batch 64 x 2, five epochs, seed 42, validation cadence and snapshots. Only
the network, its learning rate and its schedule differ.

## Latent critics

These read cached frozen V-JEPA 2.1 ViT-B latents. They never encode pixels during training; only
`badger encode-latents` runs the encoder. The encoder is not aligned to the critic objective. Only the
transformer trains.

**`latent_critic`** (`LatentCritic`) takes, per sample, 3 cameras by 4 history frames (spaced 0.2 s) of unpooled
latents, a 4-step robot-state history, a 16-step executed action chunk and a task token. 128 learned latents and a
readout token run through 4 blocks: self-attention, cross-attention to the projected visual tokens, and SwiGLU
(width 384, 6 heads). It has two heads:

- a 201-bin return distribution (MLP, hidden 512), trained with cross-entropy;
- an auxiliary decoder that predicts the latents of the clip 16 frames ahead (L1, valid targets only). It never
  feeds the value.

Loss: `loss_q + latent.loss_weight * loss_pred`. With `input.use_actions: false` the action tokens are dropped
and the critic estimates `V(s)`. The value estimate is `sum_j p_j r_j` over the bin centers.

**`factorized_latent_critic`** (`FactorizedLatentCritic`) uses the same transformer. The return head is replaced
by a 201-bin **duration** distribution over steps remaining (`[0, max_episode_length]`) and one **failure** logit.

- Loss: `CE(duration) + value.outcome_weight * BCE(failure) + latent.loss_weight * loss_pred`.
- The failure penalty is in no target, loss or gradient.
- Q is reconstructed afterwards as `Q = -E[duration] - C * P(failure)` (probability-weighted, the primary
  estimator). The hard version uses `P >= 0.5` instead.
- `value.failure_penalty` is only the default `C` for metrics and best-checkpoint selection.

### Loss weighting (`models/critics/weighting.py`)

A `supervision_weighting` block in the model config weights the value cross-entropy by task and anchor frame.

- `profile: uniform`: weight 1 everywhere. The plain loss path is used.
- `profile: onset_ramp`: each task lists a divergence `onset` frame, or `null` for weight 1. The weight is
  `min_weight` before the onset window. It rises linearly to 1 across the `ramp_frames`-wide window centered on
  the onset, and stays 1 after it. Human and autonomous episodes of a task share the weight.
- `normalization: global_mean` divides the weighted loss by the mean weight over the training anchors. That
  constant is fixed before training. `none` leaves the weights unnormalized.
- With onsets present, under either profile, validation also reports `pre`, `transition` and `post` phase metrics.
  The phases are `t < o - 16`, `o - 16 <= t <= o + 16` and `t > o + 16`.
- Evaluation is always unweighted.

New profiles are added to `PROFILES`.
