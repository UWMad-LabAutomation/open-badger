"""SL, RECAP and RECAP+ flow-matching objectives on the official GR00T action head.

The arithmetic is that of ``FlowmatchingActionHead.forward`` (robocasa-benchmark/Isaac-GR00T): ``t = (s - Beta(1.5, 1)) / s``,
``x_t = (1 - t) noise + t a``, target velocity ``a - noise``, squared error masked by ``action_mask`` and divided by the
batch's total mask. ``error_i`` below is the masked squared error summed over sample ``i``, so with ``M = sum(mask)``:

    L_FM(SL)      = sum_i error_i / M                                     (identical to the official loss)
    L_RECAP       = sum_i error_i / M + alpha * sum_i error^c_i / M
    L_RECAP+      = sum_i error_i / M + alpha * sum_i w_i error^c_i / M

``error^c`` is the same sample with the advantage indicator in the prompt. Both branches share the noise and the
timestep, and ``w = 1`` makes RECAP+ equal RECAP. The advantages, labels and ``alpha`` are inputs, never modified here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

MODES = ("sl", "recap", "recap_plus")


@dataclass(frozen=True)
class ObjectiveConfig:
    """Objective mode and the weight ``alpha`` of the advantage-conditioned term."""

    mode: str = "recap_plus"
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown objective mode {self.mode!r}; expected one of {MODES}.")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative.")

    @property
    def conditioned(self) -> bool:
        """Whether the advantage-conditioned branch is trained."""
        return self.mode != "sl"


def branch_errors(head: Any, branches: Sequence[Mapping[str, torch.Tensor]], action_input: Mapping[str, torch.Tensor]) -> list[torch.Tensor]:
    """Masked squared flow-matching error of every sample for each backbone output in ``branches``.

    All branches see the same noised actions and timestep. ``head`` is the official ``FlowmatchingActionHead``;
    a single branch reproduces its ``forward`` operation by operation, including the order of random draws.
    """
    if head.config.expand_batch is not None:
        raise ValueError("expand_batch is not supported.")
    head.set_frozen_modules_to_eval_mode()
    features = [head.process_backbone_output(_BranchOutput(b)) for b in branches]

    actions = action_input["action"]
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
    t = head.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)[:, None, None]
    noisy = (1 - t) * noise + t * actions
    velocity = actions - noise
    t_discrete = (t[:, 0, 0] * head.num_timestep_buckets).long()
    embodiment = action_input["embodiment_id"]
    mask = action_input["action_mask"]

    state = head.state_encoder(action_input["state"], embodiment)
    action = head.action_encoder(noisy, t_discrete, embodiment)
    if head.config.add_pos_embed:
        positions = torch.arange(action.shape[1], dtype=torch.long, device=actions.device)
        action = action + head.position_embedding(positions).unsqueeze(0)
    future = head.future_tokens.weight.unsqueeze(0).expand(actions.shape[0], -1, -1)
    sequence = torch.cat((state, future, action), dim=1)

    errors = []
    for out in features:
        hidden = head.model(
            hidden_states=sequence, encoder_hidden_states=out["backbone_features"],
            encoder_attention_mask=out["backbone_attention_mask"], timestep=t_discrete, return_all_hidden_states=False,
        )
        pred = head.action_decoder(hidden, embodiment)[:, -actions.shape[1]:]
        errors.append((F.mse_loss(pred, velocity, reduction="none") * mask).flatten(1).sum(1))
    return errors


class _BranchOutput(dict):
    """A backbone output with the attribute access the official ``process_backbone_output`` expects."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def combine(
    config: ObjectiveConfig,
    error: torch.Tensor,
    mask_total: torch.Tensor,
    conditioned_error: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The scalar loss and its detached terms from per-sample errors (see the module docstring)."""
    unconditional = error.sum() / mask_total
    terms = {"fm_unconditional": unconditional.detach()}
    if not config.conditioned:
        return unconditional, terms
    if conditioned_error is None:
        raise ValueError(f"Mode {config.mode!r} needs the conditioned branch.")
    if config.mode == "recap_plus":
        if weight is None:
            raise ValueError("recap_plus needs per-sample weights.")
        w = weight.to(conditioned_error.dtype)
    else:
        w = torch.ones_like(conditioned_error)
    raw = conditioned_error.sum() / mask_total
    weighted = (w * conditioned_error).sum() / mask_total
    terms.update(fm_conditioned=raw.detach(), fm_conditioned_weighted=weighted.detach(), mean_weight=w.mean().detach())
    return unconditional + config.alpha * weighted, terms
