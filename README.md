# Open Badger

Code for *Predictive Distributional Value Estimation for Offline VLA Post-Training* (CS 839). It trains a value
critic on frozen V-JEPA 2.1 latents of RoboCasa kitchen episodes, turns the critic into offline advantage labels,
post-trains GR00T N1.5 with them (SL, RECAP, RECAP+) and evaluates the policies in the RoboCasa simulator on
recorded scenes. Every experiment of the paper is a command listed below.

## Reproduce the paper

Work through the folders in order. Each README lists its inputs, the exact commands, the outputs and where the
paper's numbers come from.

| Step | Folder | Where it runs | Paper |
|---|---|---|---|
| 0 | [experiments/00-environment](experiments/00-environment/README.md): the three Docker images, AWS setup | local, AWS | |
| 1 | [experiments/01-data](experiments/01-data/README.md): RoboCasa data, splits, VLA subset, latent cache | local (CPU, then GPU) | |
| 2 | [experiments/02-final-critic](experiments/02-final-critic/README.md): the final V-JEPA state-value critic | local GPU | Table 1 |
| 3 | [experiments/03-critic-experiments](experiments/03-critic-experiments/README.md): scaling sweeps, action ablation, divergence weighting, ResNet-18 baseline | local GPU | Fig. 2, Table 1 |
| 4 | [experiments/04-divergence-analysis](experiments/04-divergence-analysis/README.md): outcome divergence and onsets | local GPU | Fig. 3, Table 2 |
| 5 | [experiments/05-advantage-labels](experiments/05-advantage-labels/README.md): advantage labels and thresholds | local GPU | |
| 6 | [experiments/06-vla-post-training](experiments/06-vla-post-training/README.md): GR00T SL, RECAP, RECAP+ | **SageMaker** | |
| 7 | [experiments/07-sim-evaluation](experiments/07-sim-evaluation/README.md): replay gate and policy evaluation | **SageMaker** | Table 3 |

Steps 2 to 5 need one GPU with up to 16 GB of memory. Step 1 needs about 20 GB of downloaded data and 255 GB for the
latent cache. Steps 6 and 7 use SageMaker `ml.g6e` instances (one L40S).

## Configs

All settings live in [configs/](configs/README.md): one master config per model, one for the data, and a small
override file per experiment. Nothing is set on the command line that the paper's result depends on.

## Layout

```text
configs/               Master configs, experiment overrides, analysis and SageMaker settings
experiments/           One README per paper experiment (start here)
src/open_badger/       The `badger` command and everything behind it
  models/              Value critics: latent (V-JEPA), ResNet-18; base classes
  data/                RoboCasa conversion, return labels, splits, latent cache
  training/            Training loop, checkpoints, sweeps
  evaluation/          Critic evaluation
  analysis/            Outcome divergence and advantage labels
  groot/               GR00T N1.5 post-training: SL, RECAP, RECAP+
  sim/                 Recorded-scene simulation: replay gate, rollouts, success statistics
  launch/              SageMaker job specs
tools/docker/          The three Dockerfiles
tools/aws/             ECR push and credentials helpers
docs/                  Reference: models, training, analysis
tests/                 CPU tests
```

`badger --help` lists every command. Run the tests on the CPU:

```bash
docker run --rm --entrypoint python -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src -e CUDA_VISIBLE_DEVICES= open-badger:dev -m pytest -q tests
```

## Reference

| Topic | Document |
|---|---|
| Models, return conventions, loss weighting | [docs/models.md](docs/models.md) |
| Training CLI, checkpoints, resuming, metrics, sweeps, cloud jobs | [docs/training.md](docs/training.md) |
| Divergence and advantage-label methods | [docs/analysis.md](docs/analysis.md) |
| Tests | [tests/README.md](tests/README.md) |
