# Tests

CPU-only contract tests, grouped by `data/`, `models/`, `training/` and `launch/`. Real checkpoints,
datasets and GPUs are not used; models and datasets are small fakes.

```bash
docker run --rm --entrypoint python -v $PWD:/workspace/open-badger -w /workspace/open-badger \
  -e PYTHONPATH=/workspace/open-badger/src:/workspace/open-badger -e CUDA_VISIBLE_DEVICES= \
  open-badger:dev -m pytest -q tests
```

The critic work is covered by `models/test_predictive_critic.py`, `models/test_factorized_critic.py`
(including the evaluation scripts end to end on a fake dataset) and `training/test_training.py`
(variants, overrides, validation metric filing).
