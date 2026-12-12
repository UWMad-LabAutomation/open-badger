# Configs

Every setting lives in one **master** config. An experiment is a small file that names masters and overrides what differs.

| Directory | Contents |
|---|---|
| `models/` | One master per model: `latent_critic.yaml` (V-JEPA critic), `resnet18_critic.yaml`, `groot_n1_5.yaml`. Each holds the model, input, value head, training schedule and fine-tuning strategies of the paper's final recipe. |
| `data/` | `robocasa_latents.yaml` (cached V-JEPA latents) and `robocasa_frames.yaml` (raw frames) for the critics. `robocasa_tasks.yaml` is the 17-task list, shared by the model masters. |
| `experiments/critic/` | Critic training jobs: a model master, a data master and the overrides of one paper experiment. `scaling.yaml` is the Figure 2 sweep. |
| `experiments/divergence/` | The data job read by the divergence study. |
| `analysis/` | `divergence.yaml` (Figure 3, Table 2) and `advantages.yaml` (advantage labels). `divergence_onsets.yaml` holds the per-task onsets shared by the critic masters and GR00T. |
| `evaluation/` | `sim.yaml`: the RoboCasa simulation evaluation of the four policies (Table 3). |
| `launch/` | SageMaker jobs. `sagemaker.yaml` is the master; `groot*.yaml`, `sim.yaml` and `sim_gate.yaml` extend it. |

## Composition

Any file may start with `extends: <path>` (or a list of paths, relative to the file). The file is deep-merged over those masters: mappings merge key by key, lists and scalars replace, and `null` replaces a mapping. `open_badger.config.read_config` resolves it everywhere a config is read.

A training job (`experiments/critic/*.yaml`) is not merged this way. It names `model.config` and `data.config` (paths relative to the job file) and puts its changes under `model.overrides` and `data.overrides`.

## Paper experiments

| Paper item | Config |
|---|---|
| Final critic, jepa-critic-1 (Table 1) | `experiments/critic/jepa_state_value.yaml` |
| ResNet-18 baseline (Table 1) | `experiments/critic/resnet18_state_value.yaml` |
| Critic scaling (Figure 2) | `experiments/critic/scaling.yaml` over `jepa_action_conditioned.yaml` |
| Action-free ablation | `experiments/critic/jepa_state_value_original_split.yaml` |
| Divergence-weighted critic | `experiments/critic/jepa_state_value_divergence_weighted.yaml` |
| Divergence analysis (Figure 3, Table 2) | `analysis/divergence.yaml` |
| Advantage labels | `analysis/advantages.yaml` |
| GR00T SL, RECAP, RECAP+ | `models/groot_n1_5.yaml`, launched by `launch/groot.yaml` or `launch/groot_1gpu.yaml` |
| Simulation evaluation (Table 3) | `evaluation/sim.yaml`, launched by `launch/sim_gate.yaml` then `launch/sim.yaml` |

Each experiment's commands, inputs and outputs are in [experiments/](../experiments/README.md).
