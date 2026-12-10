"""Distributional Q critic over cached V-JEPA latents with an auxiliary future-latent decoder."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from open_badger.data.returns import (
    ReturnConfig,
    classes_to_returns,
    ground_truth_return,
    reconstruct_return,
    returns_to_classes,
)
from open_badger.models.registry import ModelRegistry, ValueCritic
from open_badger.training.supervision_weights import PHASES, SupervisionWeighting

# Order of the non-visual tokens; also the type-embedding index of each kind.
LATENT, READOUT, TASK, STATE, ACTION = range(5)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("predictive.width must be divisible by predictive.heads.")
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, queries, width = x.shape

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)

        mask = None if keep is None else keep[:, None, None, :]
        out = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(context)), split(self.v(context)), attn_mask=mask
        )
        return self.out(out.transpose(1, 2).reshape(batch, queries, width))


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Self-attention over the latent tokens, cross-attention to the visual tokens, SwiGLU."""

    def __init__(self, width: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width)
        self.self_attn = Attention(width, heads)
        self.cross_norm = nn.RMSNorm(width)
        self.context_norm = nn.RMSNorm(width)
        self.cross_attn = Attention(width, heads)
        self.ffn_norm = nn.RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, visual: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        h = self.self_norm(x)
        x = x + self.dropout(self.self_attn(h, h, keep))
        x = x + self.dropout(self.cross_attn(self.cross_norm(x), self.context_norm(visual)))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


def _table(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(*shape) * 0.02)


class VJEPAPredictiveQCritic(ValueCritic):
    """Q(o, a) over frozen V-JEPA 2.1 clip latents, robot state history, the action chunk and task.

    Inputs come from :class:`open_badger.data.LatentWindowDataset`. Learned latent tokens and a Q
    readout token attend to each other and to the state, action and task tokens, then cross-attend
    to the projected visual tokens. With ``predictive.loss_weight > 0`` a decoder predicts the
    future clip's latents from the shared tokens; it never feeds back into Q.
    """

    model_name = "vjepa_predictive_q_critic"

    def build_network(self) -> None:
        data_config = self.config.get("data", {}) or {}
        features = data_config.get("features", {}) or {}
        sampling = data_config.get("sampling", {}) or {}
        value_config = self.config.get("value", {}) or {}
        input_config = self.config.get("input", {}) or {}
        predictive = self.config.get("predictive", {}) or {}
        finetuning = self.config.get("finetuning", {}) or {}
        strategy = (finetuning.get("strategies", {}) or {}).get(
            str(finetuning.get("selected_strategy", "full_finetune"))
        ) or {}
        self.train_mode = str(strategy.get("train_mode", "full"))
        if self.train_mode != "full":
            raise ValueError(f"{type(self).__name__} only supports train_mode full.")

        self.num_value_bins = int(value_config.get("num_bins", 201))
        self.task_names = list(input_config.get("task_names") or [])
        self.image_keys = list(features.get("image_keys") or [])
        if not self.task_names or not self.image_keys:
            raise ValueError(f"{type(self).__name__} needs input.task_names and data.features.image_keys.")
        state_dim, action_dim = int(features["state_dim"]), int(features["action_dim"])
        self.use_actions = bool(input_config.get("use_actions", True))
        self.history_steps = int(sampling.get("observation_history_steps", 1))
        self.horizon = int(sampling.get("action_horizon", 0))
        tubelet = int(input_config.get("tubelet_size", 2))
        patch = int(input_config.get("patch_size", 16))
        height, width_px = (int(v) for v in input_config["image_size"])
        if self.horizon < 1 or self.history_steps % tubelet or height % patch or width_px % patch:
            raise ValueError(
                "Need action_horizon >= 1, history steps divisible by tubelet_size and an "
                "image size divisible by patch_size."
            )
        self.grid = (self.history_steps // tubelet, height // patch, width_px // patch)
        self.tokens_per_camera = self.grid[0] * self.grid[1] * self.grid[2]
        self.embed_dim = int(input_config.get("embed_dim", 768))

        width = int(predictive.get("width", 384))
        heads = int(predictive.get("heads", 6))
        self.loss_weight = float(predictive.get("loss_weight", 0.0))
        self.supervision = SupervisionWeighting.from_config(self.config.get("supervision_weighting"), self.task_names)
        self.weight_normalizer: float | None = None
        self.diagnostics_every = int(predictive.get("gradient_diagnostics_every", 0) or 0)
        self.accumulation = int((self.config.get("training", {}) or {}).get("gradient_accumulation_steps", 1))
        self._training_calls = 0
        cameras = len(self.image_keys)

        self.visual_proj = nn.Linear(self.embed_dim, width)
        self.visual_pos = nn.ParameterList(
            [_table(cameras, width), _table(self.grid[0], width), _table(self.grid[1], width), _table(self.grid[2], width)]
        )
        self.state_proj = nn.Linear(state_dim, width)
        self.state_pos = _table(self.history_steps, width)
        if self.use_actions:
            self.action_proj = nn.Linear(action_dim, width)
            self.action_pos = _table(self.horizon, width)
        self.task_embed = nn.Embedding(len(self.task_names), width)
        self.latents = _table(int(predictive.get("num_latents", 128)), width)
        self.readout = _table(1, width)
        self.type_embed = _table(5, width)
        self.blocks = nn.ModuleList(
            Block(width, heads, int(predictive.get("ffn_dim", 1152)), float(predictive.get("dropout", 0.1)))
            for _ in range(int(predictive.get("depth", 4)))
        )
        self.final_norm = nn.RMSNorm(width)
        self.value_head = self._make_value_head(width, value_config)
        self.value_softmax = nn.Softmax(dim=-1)

        self.future_pos = nn.ParameterList(
            [_table(cameras, width), _table(self.grid[0], width), _table(self.grid[1], width), _table(self.grid[2], width)]
        )
        self.decoder_norm = nn.RMSNorm(width)
        self.decoder_attn = Attention(width, heads)
        self.decoder_out_norm = nn.RMSNorm(width)
        self.decoder_out = nn.Linear(width, self.embed_dim)

        stats = self._load_stats(data_config)
        for key, name in (("observation.state", "state"), ("action", "action")):
            if name == "action" and not self.use_actions:
                continue
            self.register_buffer(f"{name}_q01", torch.tensor(stats[key]["q01"], dtype=torch.float32))
            self.register_buffer(f"{name}_q99", torch.tensor(stats[key]["q99"], dtype=torch.float32))
        self.to(device=self.device, dtype=self.dtype)

    @staticmethod
    def _load_stats(data_config: Mapping[str, Any]) -> Mapping[str, Any]:
        path = (data_config.get("split", {}) or {}).get("path")
        if not path:
            raise ValueError("Set data.split.path to the file written by scripts/prepare_critic_split.py.")
        return json.loads(Path(path).read_text(encoding="utf-8"))["stats"]

    @staticmethod
    def _positions(tables: nn.ParameterList) -> torch.Tensor:
        camera, time, row, col = tables
        grid = (
            camera[:, None, None, None] + time[None, :, None, None]
            + row[None, None, :, None] + col[None, None, None, :]
        )
        return grid.flatten(0, 3)

    @staticmethod
    def _normalize(values: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        span = high - low
        scaled = 2.0 * (values - low) / span.clamp_min(1e-8) - 1.0
        return torch.where(span > 0, scaled, torch.zeros_like(scaled))

    @property
    def preprocessor_handles_device(self) -> bool:
        return True

    def preprocess_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        latents = batch["latents"].to(self.device)
        expected = (len(self.image_keys), self.tokens_per_camera, self.embed_dim)
        if latents.ndim != 4 or tuple(latents.shape[1:]) != expected:
            raise ValueError(f"latents must be [batch, {', '.join(map(str, expected))}], got {tuple(latents.shape)}.")
        state = batch["observation.state"].to(self.device, torch.float32)
        if state.shape[1] != self.history_steps:
            raise ValueError("State history does not match data.sampling.")
        inputs = {
            "latents": latents,
            "state": self._normalize(state, self.state_q01, self.state_q99),
            "task_id": batch["task_id"].to(self.device, torch.long).reshape(-1),
        }
        if self.use_actions:
            action = batch["action"].to(self.device, torch.float32)
            if action.shape[1] != self.horizon:
                raise ValueError("Action horizon does not match data.sampling.")
            inputs["action"] = self._normalize(action, self.action_q01, self.action_q99)
            inputs["action_is_pad"] = batch["action_is_pad"].to(self.device, torch.bool)
        if "future_latents" in batch:
            inputs["future_latents"] = batch["future_latents"].to(self.device)
            inputs["future_valid"] = batch["future_valid"].to(self.device, torch.bool).reshape(-1)
        return inputs

    def forward(self, inputs: Mapping[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        latents = inputs["latents"]
        batch = latents.shape[0]
        types = self.type_embed
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=latents.is_cuda):
            visual = self.visual_proj(latents.flatten(1, 2).float()) + self._positions(self.visual_pos)
            parts = [
                (self.latents + types[LATENT]).expand(batch, -1, -1),
                (self.readout + types[READOUT]).expand(batch, -1, -1),
                (self.task_embed(inputs["task_id"]) + types[TASK])[:, None],
                self.state_proj(inputs["state"]) + self.state_pos + types[STATE],
            ]
            if self.use_actions:
                parts.append(self.action_proj(inputs["action"]) + self.action_pos + types[ACTION])
            tokens = torch.cat(parts, dim=1)
            keep = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
            if self.use_actions:
                keep[:, -self.horizon :] = ~inputs["action_is_pad"]
            for block in self.blocks:
                tokens = block(tokens, visual, keep)
            shared = self.final_norm(tokens)
        readout = shared[:, self.latents.shape[0]].float()
        logits = self.value_head(readout)
        outputs = {"logits": logits, "probabilities": self.value_softmax(logits), "readout": readout}
        if self.loss_weight > 0 and "future_latents" in inputs:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=latents.is_cuda):
                queries = self._positions(self.future_pos).expand(batch, -1, -1)
                decoded = queries + self.decoder_attn(self.decoder_norm(queries), shared, keep)
                predicted = self.decoder_out(self.decoder_out_norm(decoded))
            outputs["predicted_future"] = predicted.view_as(inputs["future_latents"])
        return outputs

    def _prediction_loss(
        self, inputs: Mapping[str, torch.Tensor], outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        if "predicted_future" not in outputs:
            return None
        valid = inputs["future_valid"]
        if not bool(valid.any()):
            return None
        predicted = outputs["predicted_future"][valid].float()
        return (predicted - inputs["future_latents"][valid].float()).abs().mean()

    def _diagnostics_due(self) -> bool:
        calls, self._training_calls = self._training_calls, self._training_calls + 1
        if not self.diagnostics_every or calls % self.accumulation:
            return False
        return (calls // self.accumulation + 1) % self.diagnostics_every == 0

    def _gradient_diagnostics(self, loss_q: torch.Tensor, loss_pred: torch.Tensor) -> dict[str, float]:
        """Q and prediction gradients on the shared blocks; leaves ``.grad`` untouched."""
        per_block = [[p for p in block.parameters() if p.requires_grad] for block in self.blocks]
        params = [p for block in per_block for p in block]
        grads_q = torch.autograd.grad(loss_q, params, retain_graph=True, allow_unused=True)
        grads_p = torch.autograd.grad(loss_pred, params, retain_graph=True, allow_unused=True)

        def stats(pairs: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]]) -> torch.Tensor:
            totals = torch.zeros(3, dtype=torch.float32, device=self.device)
            for g_q, g_p, p in pairs:
                g_q = torch.zeros_like(p) if g_q is None else g_q
                g_p = torch.zeros_like(p) if g_p is None else g_p
                g_q, g_p = g_q.float(), g_p.float()
                totals += torch.stack([(g_q * g_p).sum(), g_q.square().sum(), g_p.square().sum()])
            return totals

        eps = 1e-12
        pairs = list(zip(grads_q, grads_p, params))
        dot, q_sq, p_sq = stats(pairs).tolist()
        metrics = {
            "grad_qp_dot": dot,
            "grad_qp_cosine": dot / (q_sq**0.5 * p_sq**0.5 + eps),
            "grad_weighted_pred_to_q_ratio": self.loss_weight * p_sq**0.5 / (q_sq**0.5 + eps),
        }
        offset = 0
        for index, block in enumerate(per_block):
            b_dot, b_q, b_p = stats(pairs[offset : offset + len(block)]).tolist()
            metrics[f"grad_qp_dot_block{index}"] = b_dot
            metrics[f"grad_qp_cosine_block{index}"] = b_dot / (b_q**0.5 * b_p**0.5 + eps)
            metrics[f"grad_weighted_pred_to_q_ratio_block{index}"] = (
                self.loss_weight * b_p**0.5 / (b_q**0.5 + eps)
            )
            offset += len(block)
        return metrics

    def configure_supervision(self, task_ids: torch.Tensor, frames: torch.Tensor) -> float | None:
        """Fix the weight normalizer from the training anchors' tasks and frames; ``None`` without weighting."""
        if self.supervision is None:
            return None
        self.weight_normalizer = self.supervision.fixed_mean(task_ids, frames)
        return self.weight_normalizer

    def supervision_identity(self) -> dict[str, Any] | None:
        if self.supervision is None:
            return None
        return {**self.supervision.to_dict(), "normalizer": self.weight_normalizer}

    def _weighted_value_loss(self, batch: Mapping[str, Any], outputs: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """``(mean(weight * CE) / normalizer, batch mean of the raw weights)``."""
        if self.weight_normalizer is None:
            raise RuntimeError("Call configure_supervision() with the training anchors before training with supervision_weighting.")
        logits = outputs["logits"]
        weights = self.supervision.weights(
            torch.as_tensor(batch["task_id"], device=logits.device), torch.as_tensor(batch["frame_index"], device=logits.device)
        ).to(torch.float32)
        losses = self.sample_losses(batch, outputs)
        return (weights * losses).mean() / self.weight_normalizer, weights.mean()

    def _phase_numerators(self, batch: Mapping[str, Any], outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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

    def training_step(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Training returns ``L_Q + loss_weight * L_P`` (``L_Q`` weighted when configured); evaluation returns the unweighted ``L_Q``."""
        inputs = self.preprocess_batch(batch)
        outputs = self(inputs)
        loss_q = self.compute_loss(batch, outputs)
        loss_value, weight_mean = loss_q, None
        if self.training and self.supervision is not None and self.supervision.weighted:
            loss_value, weight_mean = self._weighted_value_loss(batch, outputs)
        loss_pred = self._prediction_loss(inputs, outputs)
        total = loss_value if loss_pred is None else loss_value + self.loss_weight * loss_pred
        metrics: dict[str, Any] = {}
        if self.training and self._diagnostics_due() and loss_pred is not None:
            metrics.update(self._gradient_diagnostics(loss_value, loss_pred))
        with torch.no_grad():
            metrics.update(self.compute_metrics(batch, outputs))
            metrics["loss_q"] = loss_q.detach()
            metrics["loss_total"] = total.detach()
            if not self.training and self.supervision is not None and self.supervision.onsets:
                metrics.update(self._phase_numerators(batch, outputs))
            if weight_mean is not None:
                metrics["loss_q_weighted"] = loss_value.detach()
                metrics["supervision_weight_mean"] = weight_mean.detach()
                metrics["supervision_weight_normalizer"] = self.weight_normalizer
            if loss_pred is not None:
                metrics["loss_pred"] = loss_pred.detach()
                metrics["loss_pred_weighted"] = self.loss_weight * loss_pred.detach()
        return {
            "loss": total if self.training else loss_q,
            "outputs": outputs,
            "metrics": self._normalize_metrics(metrics),
        }

    def compute_metrics(self, batch: Any, outputs: Any) -> dict[str, float]:
        from open_badger.data.returns import ReturnConfig, classes_to_returns

        metrics = super().compute_metrics(batch, outputs)
        config = ReturnConfig.from_mapping(self.config.get("value") or {})
        grid = classes_to_returns(torch.arange(self.num_value_bins), config).to(outputs["logits"].device)
        expected = (outputs["probabilities"].float() * grid).sum(dim=-1)
        target = torch.as_tensor(batch["return"], device=expected.device).float().reshape(-1)
        metrics["expected_return_mae"] = (expected - target).abs().mean()
        # Error as a fraction of the typical return size, so runs with different penalties compare.
        metrics["normalized_return_mae"] = metrics["expected_return_mae"] / target.abs().mean().clamp_min(1e-6)
        # Error as a fraction of the whole return support, a fixed denominator within one value config.
        metrics["support_normalized_return_mae"] = metrics["expected_return_mae"] / -config.min_return
        return metrics

    def _group_learning_rates(self, optimizer_config: Mapping[str, Any]) -> dict[str, float]:
        return {"critic": float(optimizer_config.get("learning_rate", 3.0e-4))}

    def _parameter_group(self, name: str) -> str:
        return "critic"


class VJEPAFactorizedCritic(VJEPAPredictiveQCritic):
    """The predictive critic with a duration head and a failure head in place of the Q head.

    ``value_head`` is a distribution over the steps left in the episode, on ``value.num_bins`` bins
    spanning ``[0, value.max_episode_length]`` steps. ``outcome_head`` is the logit that the episode
    fails. The failure penalty is in no target, loss or gradient: ``reconstructed_return`` applies
    any penalty at inference, with ``value.failure_penalty`` only the default. Evaluation returns
    the supervised loss (duration plus weighted outcome) without the prediction term.
    """

    model_name = "vjepa_factorized_critic"

    def build_network(self) -> None:
        super().build_network()
        if self.supervision is not None:
            raise ValueError("supervision_weighting is only implemented for the predictive Q critic.")
        value_config = self.config.get("value", {}) or {}
        width = int((self.config.get("predictive", {}) or {}).get("width", 384))
        self.outcome_head = nn.Linear(width, 1)
        self.outcome_weight = float(value_config.get("outcome_weight", 1.0))
        self.failure_penalty = float(value_config.get("failure_penalty", 1200.0))
        self.duration_config = dataclasses.replace(
            ReturnConfig.from_mapping(value_config), failure_penalty=0.0
        )
        grid = classes_to_returns(torch.arange(self.num_value_bins), self.duration_config)
        self.register_buffer("duration_grid", grid, persistent=False)
        self.to(device=self.device, dtype=self.dtype)

    def forward(self, inputs: Mapping[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        outputs = super().forward(inputs, **kwargs)
        logit = self.outcome_head(outputs["readout"]).squeeze(-1)
        outputs["failure_logit"] = logit
        outputs["failure_probability"] = torch.sigmoid(logit)
        return outputs

    def duration_return(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Expected duration return, the non-positive ``-step_penalty * remaining steps``."""
        return (outputs["probabilities"].float() * self.duration_grid).sum(dim=-1)

    def expected_duration(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return -self.duration_return(outputs) / self.duration_config.step_penalty

    def reconstructed_return(
        self, outputs: Mapping[str, torch.Tensor], failure_penalty: float | None = None, *, hard: bool = False
    ) -> torch.Tensor:
        penalty = self.failure_penalty if failure_penalty is None else failure_penalty
        return reconstruct_return(
            self.duration_return(outputs), outputs["failure_probability"], penalty, hard=hard
        )

    def _duration_targets(self, batch: Mapping[str, Any], device: torch.device) -> torch.Tensor:
        steps = torch.as_tensor(batch["steps_remaining"], device=device).float().reshape(-1)
        return returns_to_classes(-self.duration_config.step_penalty * steps, self.duration_config).to(device)

    @staticmethod
    def _failed(batch: Mapping[str, Any], device: torch.device) -> torch.Tensor:
        return ~torch.as_tensor(batch["success"], device=device).bool().reshape(-1)

    def duration_loss(self, batch: Mapping[str, Any], outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        logits = outputs["logits"]
        return F.cross_entropy(logits.float(), self._duration_targets(batch, logits.device))

    def outcome_loss(self, batch: Mapping[str, Any], outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        logit = outputs["failure_logit"]
        return F.binary_cross_entropy_with_logits(logit.float(), self._failed(batch, logit.device).float())

    def compute_loss(self, batch: Any, outputs: Any) -> torch.Tensor:
        return self.duration_loss(batch, outputs) + self.outcome_weight * self.outcome_loss(batch, outputs)

    def return_bucket_width(self) -> float:
        """Width of one bin of a return grid spanning the longest episode plus the default penalty."""
        config = dataclasses.replace(self.duration_config, failure_penalty=self.failure_penalty)
        return -config.min_return / (self.num_value_bins - 1)

    def compute_metrics(self, batch: Any, outputs: Any) -> dict[str, float]:
        device = outputs["logits"].device
        step = self.duration_config.step_penalty
        probabilities = outputs["probabilities"].float()
        targets = self._duration_targets(batch, device)
        steps = torch.as_tensor(batch["steps_remaining"], device=device).float().reshape(-1)
        failed = self._failed(batch, device)
        failure = outputs["failure_probability"].float()
        truth = ground_truth_return(steps, ~failed, self.failure_penalty, step).to(device)
        mae = (self.reconstructed_return(outputs) - truth).abs().mean()
        bins = torch.arange(self.num_value_bins, device=device)
        return {
            "accuracy": (probabilities.argmax(dim=-1) == targets).float().mean(),
            "expected_abs_bin_error": ((probabilities * bins).sum(dim=-1) - targets).abs().mean(),
            "mean_abs_bin_error": (probabilities.argmax(dim=-1) - targets).abs().float().mean(),
            "expected_duration_mae": (self.expected_duration(outputs) - steps).abs().mean(),
            "outcome_accuracy": ((failure >= 0.5) == failed).float().mean(),
            "brier": (failure - failed.float()).square().mean(),
            "mean_pred_failure_prob": failure.mean(),
            "actual_failure_rate": failed.float().mean(),
            "expected_return_mae": mae,
            "expected_return_mae_hard": (self.reconstructed_return(outputs, hard=True) - truth).abs().mean(),
            "expected_return_bucket_error": mae / self.return_bucket_width(),
        }

    def _factorized_gradient_diagnostics(
        self, objectives: Mapping[str, tuple[torch.Tensor, float]]
    ) -> dict[str, float]:
        """Per-objective gradient norms, pairwise cosines and weighted ratios on the shared blocks.

        ``objectives`` maps a name to ``(loss, weight)``. ``.grad`` is left untouched.
        """
        per_block = [[p for p in block.parameters() if p.requires_grad] for block in self.blocks]
        params = [p for block in per_block for p in block]
        grads = {}
        for name, (loss, _) in objectives.items():
            raw = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            grads[name] = [torch.zeros_like(p) if g is None else g.float() for g, p in zip(raw, params)]
        names, eps = list(objectives), 1e-12

        def scope(low: int, high: int, suffix: str) -> dict[str, float]:
            out: dict[str, float] = {}
            norm = {
                n: torch.sqrt(sum(g.square().sum() for g in grads[n][low:high])).item() for n in names
            }
            for n in names:
                out[f"grad_norm_{n}{suffix}"] = norm[n]
                out[f"grad_wnorm_{n}{suffix}"] = objectives[n][1] * norm[n]
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    dot = sum((x * y).sum() for x, y in zip(grads[a][low:high], grads[b][low:high])).item()
                    out[f"grad_cos_{a}_{b}{suffix}"] = dot / (norm[a] * norm[b] + eps)
                    out[f"grad_ratio_{b}_to_{a}{suffix}"] = (
                        objectives[b][1] * norm[b] / (objectives[a][1] * norm[a] + eps)
                    )
            return out

        metrics = scope(0, len(params), "")
        offset = 0
        for index, block in enumerate(per_block):
            metrics.update(scope(offset, offset + len(block), f"_block{index}"))
            offset += len(block)
        return metrics

    def training_step(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        inputs = self.preprocess_batch(batch)
        outputs = self(inputs)
        loss_duration = self.duration_loss(batch, outputs)
        loss_outcome = self.outcome_loss(batch, outputs)
        loss_pred = self._prediction_loss(inputs, outputs)
        supervised = loss_duration + self.outcome_weight * loss_outcome
        total = supervised if loss_pred is None else supervised + self.loss_weight * loss_pred
        metrics: dict[str, Any] = {}
        if self.training and self._diagnostics_due():
            objectives = {"duration": (loss_duration, 1.0), "outcome": (loss_outcome, self.outcome_weight)}
            if loss_pred is not None:
                objectives["pred"] = (loss_pred, self.loss_weight)
            metrics.update(self._factorized_gradient_diagnostics(objectives))
        with torch.no_grad():
            metrics.update(self.compute_metrics(batch, outputs))
            metrics["loss_duration"] = loss_duration.detach()
            metrics["loss_outcome"] = loss_outcome.detach()
            metrics["loss_outcome_weighted"] = self.outcome_weight * loss_outcome.detach()
            metrics["loss_total"] = total.detach()
            if loss_pred is not None:
                metrics["loss_pred"] = loss_pred.detach()
                metrics["loss_pred_weighted"] = self.loss_weight * loss_pred.detach()
        return {
            "loss": total if self.training else supervised,
            "outputs": outputs,
            "metrics": self._normalize_metrics(metrics),
        }


ModelRegistry.register("vjepa_predictive_q_critic")(VJEPAPredictiveQCritic)
ModelRegistry.register("vjepa_factorized_critic")(VJEPAFactorizedCritic)
