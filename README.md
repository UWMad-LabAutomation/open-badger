# Open Badger

Open Badger trains robot policies and the value critics that score them. Two tracks are active:

- **VLA fine-tuning**: supervised fine-tuning of MolmoAct2 on LeRobot datasets.
- **Value critics**: RECAP-style distributional critics over frozen V-JEPA 2.1 latents (the more developed
  track). They feed offline advantage labels for advantage-conditioned policy post-training.

## Documentation

| Topic | Document |
|---|---|
| Models: registry, MolmoAct2, RECAP, image and latent critics, return conventions, loss weighting | [docs/models.md](docs/models.md) |
| Training: configs, data preparation, running and resuming, metrics, evaluation, sweeps, cloud jobs | [docs/training.md](docs/training.md) |
| Analysis: latent distances, outcome divergence, offline advantage labels | [docs/analysis.md](docs/analysis.md) |
| GR00T N1.5 post-training (SL, RECAP, RECAP+), advantage thresholds, simulation evaluation plan | [docs/groot.md](docs/groot.md) |
| Experiments: status, results, open questions and the final state-value critic | [docs/experiments.md](docs/experiments.md) |
| What the 2026-12 refactor renamed, moved and removed | [docs/changes.md](docs/changes.md) |
| Tests | [tests/README.md](tests/README.md) |
| API reference (classes and functions) | `doxygen Doxyfile` on a host with doxygen (it is not in the image), then open `docs/api/html/index.html` |

## Quick start

```bash
./container.sh build                                   # CUDA development image (open-badger:dev)
./container.sh run badger train --help     # every training option
./container.sh run badger train --config configs/training/critics/latent/state_value.yaml \
  --checkpoint-dir outputs/checkpoints/my-run
```

The container mounts the repository, keeps the Hugging Face cache in `.cache/huggingface` and forwards
`WANDB_API_KEY`, `HF_TOKEN` and `OPEN_BADGER_*`. Tests run on the CPU:

```bash
docker run --rm --entrypoint python -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src -e CUDA_VISIBLE_DEVICES= open-badger:dev -m pytest -q tests
```

## Repository layout

```text
configs/
├── models/{vla,critics}/      Model files (a file can hold named variants)
├── data/                      Dataset, sampling and DataLoader settings
├── training/                  Jobs: vla/, critics/{recap,image,latent}/, critics/latent/experiments/
├── sweeps/                    Sequential experiment sweeps
├── analysis/                  distances.yaml, divergence.yaml, advantages.yaml
└── launch/                    SageMaker settings
src/open_badger/cli.py         The `badger` command: every workflow as a subcommand
src/open_badger/
├── config.py                  Job composition (model and data files, variants, overrides)
├── models/                    base.py (registry), vla/, critics/ (recap, image, latent, layers, weighting), vjepa.py
├── data/                      LeRobot reading, return labels, latent cache, provenance, RoboCasa conversion, splits
├── training/                  Training loop, datasets, checkpointing, run manifest, run driver, sweeps, audit
├── evaluation/                Critic loading, metrics, value, factorized and action-sensitivity evaluations
├── analysis/                  common.py, distances/, divergence/, advantages/
├── groot/                     GR00T N1.5 SL, RECAP and RECAP+: subset, labels, objectives, trainer
├── launch/                    SageMaker job specs and the cloud job CLI
└── logging/                   Console, TensorBoard and W&B logging
tests/                         CPU contract tests, mirroring src/open_badger
tools/                         Docker image, AWS helpers
```
