# Tests

CPU-only contract tests. The layout mirrors `src/open_badger`: `models/critics/`, `data/`, `training/`,
`analysis/{divergence,advantages}/`, `groot/`, `sim/` and `launch/`, plus the top-level `test_config.py` (composes every
shipped config), `test_evaluation.py` and `test_experiment_logging.py`. Real checkpoints,
datasets and GPUs are not used; models and datasets are small fakes. Shared fakes are top-level modules:
`synthetic_lerobot.py` and `latent_critic_fixtures.py`. Test file names must be unique, because the test folders
are not packages.

```bash
docker run --rm --entrypoint python -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src -e CUDA_VISIBLE_DEVICES= open-badger:dev -m pytest -q tests
```

Plot tests skip when matplotlib is not in the image.
