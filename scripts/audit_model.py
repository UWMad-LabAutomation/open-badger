"""Audit the model before a run: trainable parameters, precision, optimizer groups and inputs.

Builds the model exactly as scripts/train.py does and prints a report. It runs no forward or
backward pass, so it needs only enough GPU memory to hold the weights. Takes the same
arguments as train.py (for example --config, --strategy); --batch-size defaults to 2.

  ./container.sh run python3 scripts/audit_model.py --config configs/training/train_value_critic.yaml
"""

from __future__ import annotations

import sys

import torch

try:
    from open_badger.training import datasets as train_script
except ImportError:  # run as `python scripts/audit_model.py`
    import train as train_script
from open_badger.training.audit import (
    describe_batch,
    format_report,
    summarize_optimizer,
    summarize_parameters,
)
from open_badger.training.loop import (
    build_model,
    build_optimizer,
    build_training_dataloader,
)


def main() -> int:
    parser = train_script._build_parser()
    args = parser.parse_args()
    args.batch_size = args.batch_size or 2
    args.num_workers = 0 if args.num_workers is None else args.num_workers
    model_config, data_config, dataset, metadata, _ = train_script._prepare_training_data(args)
    train_script._apply_loader_overrides(args, data_config)
    model = build_model(model_config, dataset_metadata=metadata, native_metadata=dataset.meta)

    summary = summarize_parameters(model)
    optimizer = summarize_optimizer(build_optimizer(model, model_config), model)
    print(f"strategy: {model_config['finetuning']['selected_strategy']}  "
          f"train_mode: {getattr(model, 'train_mode', 'n/a')}")
    print(format_report(summary, optimizer))

    if hasattr(model, "processor"):
        batch = next(iter(build_training_dataloader(dataset, data_config, seed=0)))
        print("\nmodel inputs for one real batch:")
        print("\n".join(describe_batch(model, model.preprocess_batch(batch))))
    elif hasattr(model, "image_keys"):
        batch = next(iter(build_training_dataloader(dataset, data_config, seed=0)))
        pixels = model.preprocess_batch(batch)["pixel_values"]
        print("\nmodel inputs for one real batch:")
        print(f"pixel_values {tuple(pixels.shape)} {pixels.dtype}, cameras: {', '.join(model.image_keys)}")
    if torch.cuda.is_available():
        print(f"\nGPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return 1 if summary["violations"] or optimizer["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
