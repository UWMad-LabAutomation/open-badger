"""Supervision bookkeeping and return-error reporting shared by the critics that validate by divergence phase."""

from __future__ import annotations

from typing import Any

import torch

from open_badger.data.returns import ReturnConfig, classes_to_returns
from open_badger.models.critics.weighting import PHASES, SupervisionWeighting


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
