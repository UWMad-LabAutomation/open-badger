# Changes in the 2026-12 refactor

Branch `matt/refactor`. Nothing keeps the old names working: there are no aliases, no deprecated flags and no
compatibility shims. Use this list to update commands, configs and notes written before the refactor.

## Removed

- **Six-task action divergence**: `scripts/analyze_action_divergence.py`, `analysis/action_*.py`, `analysis/actions.py`
  and `configs/analysis/action_divergence.yaml`.
- **Six-task token divergence script**: `scripts/analyze_token_divergence.py` and
  `configs/analysis/token_divergence.yaml`. The 17-task pipeline keeps every piece it used, and its config now holds
  every setting.
- **YAM data collection**: `scripts/collect.py`, `configs/collection/`, `docs/collection.md`, the `third_party/`
  pin, and the YAM part of the Dockerfile.
- **Placeholders and stubs**: `configs/distributed/`, `configs/launch/native.yaml`, the ACT, pi0, pi05, OpenVLA,
  RLDX-1 and diffusion-policy model configs, `open_badger.inference` and `benchmarks/`.
- **Compatibility shims**: the old model names (see below), and the flags `--smoke-test`,
  `--inference-smoke-test` and `--max-steps`.

## Model names (`model.name`)

| Before | Now |
|---|---|
| `vjepa_predictive_q_critic` | `latent_critic` |
| `vjepa_factorized_critic` | `factorized_latent_critic` |
| `recap_value_critic` | `recap_critic` |
| `dinov2_value_critic` | `dinov2_image_critic` |
| `vjepa2_value_critic` | `vjepa_image_critic` |

Class names follow: `LatentCritic`, `FactorizedLatentCritic`, `RECAPCritic`, `DINOv2ImageCritic`,
`VJEPAImageCritic`, `ImageCritic`.

The default checkpoint folder is named after the model. New runs write to `.../latent_critic/...`, while runs from
before the refactor stay under `.../vjepa_predictive_q_critic/...`. Evaluating an old checkpoint works through
its job config. Resuming an old run does not, because the model name is part of the checkpoint identity.

## Config keys

| Before | Now |
|---|---|
| `model.variant: predictive` | `model.variant: latent` |
| `model.variant: value_critic` | `model.variant: image` |
| `predictive:` block (width, depth, heads, `loss_weight`, …) | `latent:` block |
| `predictive.loss_weight` and other dotted paths (sweep `require`) | `latent.loss_weight`, … |

Job files generated before the refactor, such as `outputs/sweeps/critic_scaling/*/job.yaml`, still use
`variant: predictive`, a `predictive:` override and the old data config path. They have to be migrated before
they load again (see [Migrating old job files](#migrating-old-job-files)).

## Config files

| Before | Now |
|---|---|
| `configs/training/train.yaml` | `configs/training/vla/molmoact2.yaml` |
| `configs/training/train_value_critic.yaml` | `configs/training/critics/recap/qwen3.5-2b.yaml` |
| `configs/training/train_dinov2_critic.yaml` | `configs/training/critics/image/dinov2.yaml` |
| `configs/training/train_vjepa2_critic.yaml` | `configs/training/critics/image/vjepa2.yaml` |
| `configs/training/train_vjepa_predictive_critic.yaml` | `configs/training/critics/latent/q_critic.yaml` |
| `configs/training/train_vjepa_factorized_critic.yaml` | `configs/training/critics/latent/factorized.yaml` |
| `configs/training/train_vjepa_state_value_critic_uniform.yaml` | `configs/training/critics/latent/state_value.yaml` |
| `configs/training/train_vjepa_predictive_critic_penalty600.yaml` | `configs/training/critics/latent/experiments/q_critic_penalty600.yaml` |
| `configs/training/train_vjepa_predictive_critic_droid.yaml` | `configs/training/critics/latent/experiments/q_critic_droid.yaml` |
| `configs/training/train_vjepa_factorized_critic_state_only.yaml` | `configs/training/critics/latent/experiments/factorized_state_only.yaml` |
| `configs/training/train_vjepa_state_value_critic_divergence_weighted.yaml` | `configs/training/critics/latent/experiments/state_value_divergence_weighted.yaml` |
| `configs/data/data_reader.yaml` | `configs/data/lerobot.yaml` |
| `configs/data/value_critic.yaml` | `configs/data/droid_frames.yaml` |
| `configs/data/robocasa_value_critic.yaml` | `configs/data/robocasa_frames.yaml` |
| `configs/data/robocasa_predictive_critic.yaml` | `configs/data/robocasa_latents.yaml` |
| `configs/data/droid_predictive_critic.yaml` | `configs/data/droid_latents.yaml` |
| `configs/analysis/latent_distances.yaml` | `configs/analysis/distances.yaml` |
| `configs/analysis/all_episode_divergence.yaml` (+ `token_divergence.yaml` base) | `configs/analysis/divergence.yaml` |
| `configs/analysis/advantage_labels.yaml` | `configs/analysis/advantages.yaml` |

Analysis output folders keep their names (`outputs/latent_analysis`, `outputs/all_episode_divergence`,
`outputs/advantage_labels`), so existing results are still found and resumed.

## Command line

`scripts/` is gone. Every workflow is a subcommand of one CLI, `open_badger/cli.py`: `badger <command>`
(installed by `pip install -e .`; rebuild the image with `./container.sh build` to get it there) or
`python -m open_badger <command>`, which works without reinstalling. `badger --help` lists the commands.

| Before | Now | Library |
|---|---|---|
| `scripts/train.py` | `badger train` | `open_badger.training.run` |
| `scripts/audit_model.py` | `badger audit` | `open_badger.training.audit` |
| `scripts/run_sweep.py` | `badger sweep` | `open_badger.training.sweep_runner` |
| `scripts/cloud_jobs.py` | `badger cloud` | `open_badger.launch.jobs` |
| `scripts/prepare_dataset.py` | `badger prepare-dataset` | `open_badger.data.preparation` |
| `scripts/prepare_outcomes.py` | `badger prepare-outcomes` | `open_badger.data.outcomes` |
| `scripts/convert_robocasa.py` | `badger convert-robocasa` | `open_badger.data.robocasa` |
| `scripts/prepare_critic_split.py` | `badger critic-split` | `open_badger.data.critic_split` |
| `scripts/cache_vjepa_latents.py` | `badger encode-latents` | `open_badger.data.encode_latents` |
| `scripts/evaluate_value_critic.py` | `badger evaluate value` | `open_badger.evaluation.value` |
| `scripts/evaluate_factorized_critic.py` | `badger evaluate factorized` | `open_badger.evaluation.factorized` |
| `scripts/evaluate_action_sensitivity.py` | `badger evaluate sensitivity` | `open_badger.evaluation.sensitivity` |
| `scripts/analyze_latent_distances.py` | `badger analyze distances` | `open_badger.analysis.distances.run` |
| `scripts/analyze_all_episode_divergence.py` | `badger analyze divergence` | `open_badger.analysis.divergence.run` |
| `scripts/generate_advantage_labels.py` | `badger analyze advantages` | `open_badger.analysis.advantages.run` |

The sweep runner starts each run as `python -m open_badger train`, and the SageMaker package ships only
`src/` and `configs/`; its entry point runs `python3 -m open_badger train`.

## Modules

| Before | Now |
|---|---|
| `models/registry.py` | `models/base.py` (`Model`, `ModelRegistry`), `models/vla/molmoact2.py`, `models/critics/{base,recap,image}.py` |
| `models/predictive_critic.py` | `models/critics/latent.py` and `models/critics/layers.py` |
| `training/supervision_weights.py` | `models/critics/weighting.py` |
| `training/training.py` | `training/loop.py`; `load_training_config` moved to `open_badger/config.py` |
| `training/critic_evaluation.py` | `evaluation/metrics.py` |
| logic in `scripts/train.py` | `training/{datasets,checkpointing,manifest,run}.py` |
| logic in the evaluation scripts | `evaluation/{loading,value,factorized,sensitivity}.py` |
| `analysis/{distances,metrics,pipeline,plots,comparisons}.py` | `analysis/distances/{store,metrics,tables,plots,comparisons}.py` |
| `analysis/{channels,tokens,state,temporal,populations,reference}.py` | `analysis/divergence/` (same names) |
| `analysis/population_report.py`, `analysis/token_plots.py` | `analysis/divergence/report.py`, `analysis/divergence/plots.py` |
| `analysis/advantages.py` | `analysis/advantages/nstep.py` (+ `labels.py`, `report.py`, `curves.py`, `run.py`) |
| helpers repeated across analyses | `analysis/common.py` (`TaskPlan`, `write_json`, `pyplot`, `save_figure`, `DatasetFrames`, `prepare_device`, `correlation`) |

## Docs and tests

- `docs/critics.md`, `docs/latent_analysis.md` and `docs/state_value_critic.md` are now `docs/models.md`,
  `training.md`, `analysis.md` and `experiments.md`. `Doxyfile` builds the API reference.
- The tests mirror `src/open_badger`. Shared fakes live in `tests/latent_critic_fixtures.py`.

## Migrating old job files

The job files generated by the sweeps (`outputs/sweeps/critic_scaling/*/job.yaml`) are owned by root. Rewrite
them through docker:

```bash
docker run --rm --entrypoint bash -v $PWD/outputs:/o open-badger:dev -c \
  'grep -rlE "variant: predictive|^\s*predictive:|_predictive_critic\.yaml" /o --include=job.yaml | xargs -r sed -i -E \
   "s/variant: predictive\b/variant: latent/; s/^(\s*)predictive:/\1latent:/; s/robocasa_predictive_critic\.yaml/robocasa_latents.yaml/; s/droid_predictive_critic\.yaml/droid_latents.yaml/"'
```
