"""GR00T N1.5 with the SL, RECAP and RECAP+ training objectives, and the trainable-parameter audit."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from gr00t.model.gr00t_n1 import GR00T_N1_5
from transformers.feature_extraction_utils import BatchFeature

from open_badger.groot.objective import ObjectiveConfig, branch_errors, combine

CONDITIONED_PREFIX = "cond_eagle_"


class ObjectiveGR00T(GR00T_N1_5):
    """The official model whose ``forward`` returns the loss of the configured objective.

    The prompts with the advantage indicator arrive as ``cond_eagle_*`` inputs; the frozen backbone embeds both
    prompts of a sample, and the action head denoises the same noised chunk once per prompt.
    """

    objective_config = ObjectiveConfig("sl")

    def set_objective(self, config: ObjectiveConfig) -> None:
        """Select the objective and reset the logged terms."""
        self.objective_config = config
        self._sums: dict[str, float] = defaultdict(float)
        self._count = 0

    def pop_metrics(self) -> dict[str, float]:
        """Mean of each loss term since the last call."""
        count = max(self._count, 1)
        out = {f"objective/{k}": v / count for k, v in self._sums.items()}
        self._sums.clear()
        self._count = 0
        return out

    def save_pretrained(self, save_directory: Any, *args: Any, **kwargs: Any) -> Any:
        """Save as usual, but name the official architecture so the checkpoint loads like any other GR00T N1.5."""
        result = super().save_pretrained(save_directory, *args, **kwargs)
        path = Path(save_directory) / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["architectures"] = ["GR00T_N1_5"]
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        return result

    def forward(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        branches = [self.backbone(backbone_inputs)]
        config = self.objective_config
        if config.conditioned:
            renamed = {k[len("cond_"):]: v for k, v in backbone_inputs.items() if k.startswith(CONDITIONED_PREFIX)}
            if not renamed:
                raise ValueError(f"Mode {config.mode!r} needs cond_eagle_* inputs from the collator.")
            branches.append(self.backbone(BatchFeature(data=renamed)))
        errors = branch_errors(self.action_head, branches, action_inputs)
        loss, terms = combine(
            config, errors[0], action_inputs["action_mask"].sum(),
            errors[1] if config.conditioned else None, action_inputs.get("chunk_weight"),
        )
        if config.conditioned:
            terms["positive_fraction"] = action_inputs["advantage_label"].float().mean().detach()
        if self.training:
            for name, value in terms.items():
                self._sums[name] += float(value)
            self._count += 1
        return BatchFeature(data={"loss": loss})


def load_model(checkpoint: Path, config: ObjectiveConfig) -> ObjectiveGR00T:
    """The checkpoint with the language backbone and vision encoder frozen and the whole action head trainable."""
    model = ObjectiveGR00T.from_pretrained(
        str(checkpoint), tune_llm=False, tune_visual=False, tune_projector=True, tune_diffusion_model=True,
    )
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"
    model.set_objective(config)
    check_trainable(model)
    return model


def check_trainable(model: torch.nn.Module) -> None:
    """Raise unless exactly the backbone is frozen and every action-head parameter trains."""
    for name, parameter in model.named_parameters():
        frozen = name.startswith("backbone.")
        if frozen == parameter.requires_grad:
            raise RuntimeError(f"{name}: requires_grad={parameter.requires_grad}, expected {not frozen}.")


def parameter_report(model: torch.nn.Module, depth: int = 3) -> dict[str, Any]:
    """Trainable and frozen parameter counts in total and per module path of ``depth`` components."""
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for name, parameter in model.named_parameters():
        key = ".".join(name.split(".")[:depth])
        groups[key][0 if parameter.requires_grad else 1] += parameter.numel()
    trainable = sum(v[0] for v in groups.values())
    frozen = sum(v[1] for v in groups.values())
    return {
        "trainable": trainable, "frozen": frozen, "total": trainable + frozen,
        "modules": {k: {"trainable": v[0], "frozen": v[1]} for k, v in sorted(groups.items())},
    }
