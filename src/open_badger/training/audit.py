"""Summarize which parameters train, in what precision, and at what learning rate."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from open_badger.training.loop import (
    build_model,
    build_optimizer,
    build_training_dataloader,
)

CATEGORIES = ("value_head", "vision", "base")


def categorize(name: str) -> str:
    """Audit category of a parameter name: value head, vision or base."""
    if name.startswith("value_head"):
        return "value_head"
    if "visual" in name.split(".") or name.startswith("encoder."):
        return "vision"
    return "base"


def summarize_parameters(model: nn.Module) -> dict[str, Any]:
    """Counts, dtypes and memory per parameter category."""
    categories: dict[str, dict[str, Any]] = {
        name: {"tensors": 0, "params": 0, "trainable": 0, "dtypes": set()} for name in CATEGORIES
    }
    static_bytes = 0
    for name, parameter in model.named_parameters():
        entry = categories[categorize(name)]
        entry["tensors"] += 1
        entry["params"] += parameter.numel()
        entry["dtypes"].add(str(parameter.dtype).removeprefix("torch."))
        size = parameter.numel() * parameter.element_size()
        if parameter.requires_grad:
            entry["trainable"] += parameter.numel()
            static_bytes += 4 * size  # weight + gradient + two Adam moments (same dtype)
        else:
            static_bytes += size
    total = sum(entry["params"] for entry in categories.values())
    trainable = sum(entry["trainable"] for entry in categories.values())
    return {
        "categories": categories,
        "total": total,
        "trainable": trainable,
        "static_gb": static_bytes / 1e9,
        "violations": _violations(getattr(model, "train_mode", None), categories),
    }


def _violations(train_mode: str | None, categories: Mapping[str, Mapping[str, Any]]) -> list[str]:
    problems = []
    if train_mode == "head":
        for name in ("vision", "base"):
            if categories[name]["trainable"]:
                problems.append(f"{categories[name]['trainable']:,} {name} parameters train in {train_mode} mode")
    if train_mode and not categories["value_head"]["trainable"]:
        problems.append("the value head is not trainable")
    return problems


def summarize_optimizer(optimizer: torch.optim.Optimizer, model: nn.Module) -> dict[str, Any]:
    """Per-group learning rate and size, plus checks that each trainable tensor appears once."""
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    seen: Counter[int] = Counter()
    groups = []
    for group in optimizer.param_groups:
        kinds = Counter(categorize(names[id(p)]) for p in group["params"])
        seen.update(id(p) for p in group["params"])
        groups.append({
            "lr": group["lr"],
            "params": sum(p.numel() for p in group["params"]),
            "categories": dict(kinds),
        })
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    problems = []
    if set(seen) != trainable:
        problems.append("optimizer parameters do not match the trainable parameters")
    if any(count > 1 for count in seen.values()):
        problems.append("a parameter appears in more than one optimizer group")
    return {"groups": groups, "problems": problems}


def format_report(summary: Mapping[str, Any], optimizer: Mapping[str, Any] | None = None) -> str:
    """Text table of the parameter summary, followed by the optimizer groups and any problems."""
    lines = [f"{'category':<12}{'tensors':>9}{'params':>16}{'trainable':>16}  dtypes"]
    for name, entry in summary["categories"].items():
        lines.append(
            f"{name:<12}{entry['tensors']:>9}{entry['params']:>16,}{entry['trainable']:>16,}  "
            f"{','.join(sorted(entry['dtypes'])) or '-'}"
        )
    percent = 100 * summary["trainable"] / max(summary["total"], 1)
    lines.append(f"{'total':<12}{'':>9}{summary['total']:>16,}{summary['trainable']:>16,}  ({percent:.2f}% trainable)")
    lines.append(f"static memory (weights + grads + Adam state): ~{summary['static_gb']:.1f} GB, before activations")
    if optimizer is not None:
        lines.append("optimizer groups:")
        for group in optimizer["groups"]:
            kinds = ", ".join(f"{k}={v}" for k, v in group["categories"].items())
            lines.append(f"  lr={group['lr']:g}  params={group['params']:,}  ({kinds})")
    problems = list(summary["violations"]) + list((optimizer or {}).get("problems", []))
    lines.append("PROBLEMS: " + "; ".join(problems) if problems else "checks: OK")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Build the model as training does and print the audit; nonzero when a check fails."""
    from open_badger.training.datasets import (
        apply_loader_overrides,
        prepare_training_data,
    )
    from open_badger.training.run import build_parser

    args = build_parser().parse_args(argv)
    args.batch_size = args.batch_size or 2
    args.num_workers = 0 if args.num_workers is None else args.num_workers
    model_config, data_config, dataset, metadata, _ = prepare_training_data(args)
    apply_loader_overrides(args, data_config)
    model = build_model(model_config, dataset_metadata=metadata)

    summary = summarize_parameters(model)
    optimizer = summarize_optimizer(build_optimizer(model, model_config), model)
    print(f"strategy: {model_config['finetuning']['selected_strategy']}  "
          f"train_mode: {getattr(model, 'train_mode', 'n/a')}")
    print(format_report(summary, optimizer))

    if hasattr(model, "image_keys"):
        batch = next(iter(build_training_dataloader(dataset, data_config, seed=0)))
        pixels = model.preprocess_batch(batch)["pixel_values"]
        print("\nmodel inputs for one real batch:")
        print(f"pixel_values {tuple(pixels.shape)} {pixels.dtype}, cameras: {', '.join(model.image_keys)}")
    if torch.cuda.is_available():
        print(f"\nGPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return 1 if summary["violations"] or optimizer["problems"] else 0
