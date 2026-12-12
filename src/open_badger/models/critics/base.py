"""Distributional value-critic base shared by every critic backbone, with the supervision bookkeeping and return-error
reporting of the critics that validate by divergence phase."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from open_badger.data.returns import ReturnConfig, classes_to_returns
from open_badger.models.base import Model
from open_badger.models.critics.weighting import PHASES, SupervisionWeighting


class ValueCritic(Model):
    """Distributional value-critic machinery shared by every critic backbone.

    Subclasses build the network (a backbone plus a ``value_head`` producing
    ``value.num_bins`` logits) and implement preprocessing and ``forward``. This class
    supplies the cross-entropy loss against ``return_class``, the diagnostics, per-group
    optimizer parameters and checkpointing. Class 0 is the best return (see
    ``open_badger.data.returns``).
    """

    target_key = "return_class"
    num_value_bins: int
    train_mode: str

    def _make_value_head(self, in_features: int, value_config: Mapping[str, Any]) -> nn.Module:
        """Single ``Linear`` to the bins, or ``Linear -> GELU -> Linear`` with ``head_hidden_dim``."""
        hidden = value_config.get("head_hidden_dim")
        if hidden is None:
            return nn.Linear(in_features, self.num_value_bins)
        hidden = int(hidden)
        if hidden < 1:
            raise ValueError("value.head_hidden_dim must be a positive integer or null.")
        return nn.Sequential(
            nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, self.num_value_bins)
        )

    def _loss_inputs(self, batch: Any, outputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Validated ``(logits, return classes)`` of a batch."""
        name = type(self).__name__
        if not isinstance(batch, Mapping):
            raise TypeError(f"{name} loss batches must be mappings.")
        if self.target_key not in batch:
            raise KeyError(f"{name} training batches require the {self.target_key!r} target.")
        if not isinstance(outputs, Mapping) or not torch.is_tensor(outputs.get("logits")):
            raise TypeError(f"{name} outputs must contain a logits tensor.")
        logits = outputs["logits"]
        if logits.ndim != 2 or logits.shape[-1] != self.num_value_bins:
            raise ValueError(
                f"{name} logits must have shape "
                f"[batch, {self.num_value_bins}], got {tuple(logits.shape)}."
            )
        targets = torch.as_tensor(batch[self.target_key], device=logits.device).reshape(-1)
        if targets.shape[0] != logits.shape[0]:
            raise ValueError(f"{name} target count does not match the prediction batch size.")
        if targets.dtype.is_floating_point or bool(
            ((targets < 0) | (targets >= self.num_value_bins)).any()
        ):
            raise ValueError(
                f"{self.target_key!r} must hold integer classes in [0, {self.num_value_bins - 1}]."
            )
        return logits, targets.long()

    def compute_loss(self, batch: Any, outputs: Any) -> torch.Tensor:
        """Cross-entropy between the predicted return distribution and the return class."""
        logits, targets = self._loss_inputs(batch, outputs)
        return nn.functional.cross_entropy(logits.float(), targets)

    def sample_losses(self, batch: Any, outputs: Any) -> torch.Tensor:
        """The cross-entropy of every sample, ``[batch]``; its mean is :meth:`compute_loss`."""
        logits, targets = self._loss_inputs(batch, outputs)
        return nn.functional.cross_entropy(logits.float(), targets, reduction="none")

    def compute_metrics(self, batch: Any, outputs: Any) -> dict[str, float]:
        """Return-bin accuracy, bin errors, expected-return MAE and success mass of a batch."""
        logits = outputs["logits"].float()
        targets = torch.as_tensor(batch[self.target_key], device=logits.device).reshape(-1)
        predicted = logits.argmax(dim=-1)
        classes = torch.arange(self.num_value_bins, device=logits.device)
        expected = (outputs["probabilities"] * classes).sum(dim=-1)
        metrics = {
            "accuracy": (predicted == targets).float().mean(),
            "mean_abs_bin_error": (predicted - targets).abs().float().mean(),
            "expected_abs_bin_error": (expected - targets).abs().mean(),
        }
        value = self.config.get("value") or {}
        if value.get("max_episode_length") is not None:
            # Classes whose grid return beats the failure penalty can only come from successes,
            # so their probability mass is the model's predicted success probability.
            from open_badger.data.returns import ReturnConfig, classes_to_returns

            config = ReturnConfig.from_mapping(value)
            grid = classes_to_returns(classes, config).to(logits.device)
            success_classes = grid > -config.failure_penalty
            metrics["pred_success_mass"] = outputs["probabilities"][:, success_classes].sum(-1).mean()
            if torch.is_tensor(batch.get("success")):
                metrics["true_success_rate"] = batch["success"].float().mean()
        return metrics

    def _group_learning_rates(self, optimizer_config: Mapping[str, Any]) -> dict[str, float]:
        """Learning rate per optimizer group name, in the order groups are created."""
        raise NotImplementedError(f"{type(self).__name__} must define its optimizer groups.")

    def _parameter_group(self, name: str) -> str:
        """The optimizer group a parameter (by name) belongs to."""
        raise NotImplementedError(f"{type(self).__name__} must classify its parameters.")

    def _partial_artifact_name(self) -> str:
        """Checkpoint filename holding only the trainable tensors (non-full strategies)."""
        return "value_head.safetensors"

    def optimizer_parameter_groups(self) -> list[dict[str, Any]]:
        """Trainable parameters grouped by module, each with its own learning rate."""
        optimizer_config = (
            (self.config.get("finetuning", {}) or {}).get("optimizer", {}) or {}
        )
        rates = self._group_learning_rates(optimizer_config)
        groups: dict[str, list[nn.Parameter]] = {name: [] for name in rates}
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                groups[self._parameter_group(name)].append(parameter)
        return [
            {"params": params, "lr": rates[name]} for name, params in groups.items() if params
        ]

    def training_checkpoint_artifact(self) -> tuple[str, dict[str, torch.Tensor]]:
        """Full model for ``full``; only the trainable tensors for the other strategies."""
        if self.train_mode == "full":
            return "model.safetensors", dict(self.state_dict())
        state = self.state_dict()
        trainable = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        return self._partial_artifact_name(), {key: state[key] for key in trainable}

    def load_training_checkpoint_artifact(
        self,
        artifact_name: str,
        tensors: Mapping[str, torch.Tensor],
    ) -> None:
        """Load the trainable tensors of a checkpoint written by this critic's strategy."""
        expected_name, expected = self.training_checkpoint_artifact()
        if artifact_name != expected_name:
            raise ValueError(
                f"Checkpoint artifact {artifact_name!r} does not match the selected "
                f"strategy; expected {expected_name!r}."
            )
        if set(tensors) != set(expected):
            raise ValueError("Checkpoint tensors do not match this critic's trainable state.")
        incompatible = self.load_state_dict(dict(tensors), strict=self.train_mode == "full")
        if incompatible.unexpected_keys:
            raise ValueError(f"Checkpoint has unexpected tensors: {incompatible.unexpected_keys}.")


class PhaseReporting:
    """Mixin for a value critic that sets ``supervision`` (a ``SupervisionWeighting`` or ``None``) and ``weight_normalizer``.

    It fixes the weight normalizer from the training anchors, records the weighting in the checkpoint identity,
    and reports the return errors and the per-phase error numerators that ``open_badger.training.loop.evaluate``
    pools into ``val/<phase>_<metric>`` (see ``phase_ratios``). Batches need ``task_id``, ``frame_index``,
    ``return_class`` and ``return``.
    """

    supervision: SupervisionWeighting | None
    weight_normalizer: float | None

    def configure_supervision(self, task_ids: torch.Tensor, frames: torch.Tensor) -> float | None:
        """Fix the weight normalizer from the training anchors' tasks and frames; ``None`` without weighting."""
        if self.supervision is None:
            return None
        self.weight_normalizer = self.supervision.fixed_mean(task_ids, frames)
        return self.weight_normalizer

    def supervision_identity(self) -> dict[str, Any] | None:
        """Loss-weighting settings and normalizer recorded in the checkpoint identity, or ``None`` when unweighted."""
        if self.supervision is None:
            return None
        return {**self.supervision.to_dict(), "normalizer": self.weight_normalizer}

    def return_error_metrics(self, batch: Any, outputs: Any) -> dict[str, torch.Tensor]:
        """Expected-return MAE, and the MAE normalized by the typical return size and by the whole return support."""
        config = ReturnConfig.from_mapping(self.config.get("value") or {})
        grid = classes_to_returns(torch.arange(self.num_value_bins), config).to(outputs["logits"].device)
        expected = (outputs["probabilities"].float() * grid).sum(dim=-1)
        target = torch.as_tensor(batch["return"], device=expected.device).float().reshape(-1)
        mae = (expected - target).abs().mean()
        return {
            "expected_return_mae": mae,
            # Error as a fraction of the typical return size, so runs with different penalties compare.
            "normalized_return_mae": mae / target.abs().mean().clamp_min(1e-6),
            # Error as a fraction of the whole return support, a fixed denominator within one value config.
            "support_normalized_return_mae": mae / -config.min_return,
        }

    def _phase_numerators(self, batch: Any, outputs: Any) -> dict[str, torch.Tensor]:
        """Per phase of the task's divergence onset: the batch share and the batch mean of each error where in that phase (else 0).

        Pooled over validation groups (see ``phase_ratios``) these give the mean error per phase.
        """
        logits = outputs["logits"]
        phase = self.supervision.phases(
            torch.as_tensor(batch["task_id"], device=logits.device), torch.as_tensor(batch["frame_index"], device=logits.device)
        )
        config = ReturnConfig.from_mapping(self.config.get("value") or {})
        grid = classes_to_returns(torch.arange(self.num_value_bins), config).to(logits.device)
        probabilities = outputs["probabilities"].float()
        target = torch.as_tensor(batch["return_class"], device=logits.device).reshape(-1).long()
        errors = {
            "cross_entropy": self.sample_losses(batch, outputs),
            "expected_return_mae": ((probabilities * grid).sum(-1) - torch.as_tensor(batch["return"], device=logits.device).float().reshape(-1)).abs(),
            "expected_abs_bin_error": ((probabilities * torch.arange(self.num_value_bins, device=logits.device)).sum(-1) - target).abs(),
        }
        out = {}
        for index, name in enumerate(PHASES):
            mask = (phase == index).float()
            out[f"phase_{name}_frac"] = mask.mean()
            for metric, value in errors.items():
                out[f"phase_{name}_{metric}_num"] = (value * mask).mean()
        return out
