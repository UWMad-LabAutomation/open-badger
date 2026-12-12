"""Distributional critic over cached V-JEPA latents: Q(o, a), or V(o) without action tokens, and its transformer layers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from open_badger.models.base import ModelRegistry
from open_badger.models.critics.base import PhaseReporting, ValueCritic
from open_badger.models.critics.weighting import SupervisionWeighting


class Attention(nn.Module):
    """Multi-head attention with an optional key mask, used for both self- and cross-attention."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("latent.width must be divisible by latent.heads.")
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend from ``x`` to ``context``; ``keep`` marks the keys that may be attended to."""
        batch, queries, width = x.shape

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)

        mask = None if keep is None else keep[:, None, None, :]
        out = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(context)), split(self.v(context)), attn_mask=mask
        )
        return self.out(out.transpose(1, 2).reshape(batch, queries, width))


class SwiGLU(nn.Module):
    """Gated feed-forward layer ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated feed-forward layer."""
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
        """Self-attention, cross-attention to the visual tokens and feed-forward, each pre-normalized and residual."""
        h = self.self_norm(x)
        x = x + self.dropout(self.self_attn(h, h, keep))
        x = x + self.dropout(self.cross_attn(self.cross_norm(x), self.context_norm(visual)))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


def parameter_table(*shape: int) -> nn.Parameter:
    """Learned parameter of ``shape`` initialized from N(0, 0.02^2)."""
    return nn.Parameter(torch.randn(*shape) * 0.02)


# Order of the non-visual tokens; also the type-embedding index of each kind.
LATENT, READOUT, TASK, STATE, ACTION = range(5)


@ModelRegistry.register()
class LatentCritic(PhaseReporting, ValueCritic):
    """Q(o, a) over frozen V-JEPA 2.1 clip latents, robot state history, the action chunk and task.

    Inputs come from :class:`open_badger.data.LatentWindowDataset`. Learned latent tokens and a Q
    readout token attend to each other and to the state, action and task tokens, then cross-attend
    to the projected visual tokens. With ``latent.loss_weight > 0`` a decoder predicts the
    future clip's latents from the shared tokens; it never feeds back into Q.
    """

    model_name = "latent_critic"

    def build_network(self) -> None:
        """Build the projections, embeddings, transformer blocks, value head and future-latent decoder from the config."""
        data_config = self.config.get("data", {}) or {}
        features = data_config.get("features", {}) or {}
        sampling = data_config.get("sampling", {}) or {}
        value_config = self.config.get("value", {}) or {}
        input_config = self.config.get("input", {}) or {}
        settings = self.config.get("latent", {}) or {}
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

        width = int(settings.get("width", 384))
        heads = int(settings.get("heads", 6))
        self.loss_weight = float(settings.get("loss_weight", 0.0))
        self.supervision = SupervisionWeighting.from_config(self.config.get("supervision_weighting"), self.task_names)
        self.weight_normalizer: float | None = None
        self.diagnostics_every = int(settings.get("gradient_diagnostics_every", 0) or 0)
        self.accumulation = int((self.config.get("training", {}) or {}).get("gradient_accumulation_steps", 1))
        self._training_calls = 0
        cameras = len(self.image_keys)

        self.visual_proj = nn.Linear(self.embed_dim, width)
        self.visual_pos = nn.ParameterList(
            [parameter_table(cameras, width), parameter_table(self.grid[0], width), parameter_table(self.grid[1], width), parameter_table(self.grid[2], width)]
        )
        self.state_proj = nn.Linear(state_dim, width)
        self.state_pos = parameter_table(self.history_steps, width)
        if self.use_actions:
            self.action_proj = nn.Linear(action_dim, width)
            self.action_pos = parameter_table(self.horizon, width)
        self.task_embed = nn.Embedding(len(self.task_names), width)
        self.latents = parameter_table(int(settings.get("num_latents", 128)), width)
        self.readout = parameter_table(1, width)
        self.type_embed = parameter_table(5, width)
        self.blocks = nn.ModuleList(
            Block(width, heads, int(settings.get("ffn_dim", 1152)), float(settings.get("dropout", 0.1)))
            for _ in range(int(settings.get("depth", 4)))
        )
        self.final_norm = nn.RMSNorm(width)
        self.value_head = self._make_value_head(width, value_config)
        self.value_softmax = nn.Softmax(dim=-1)

        self.future_pos = nn.ParameterList(
            [parameter_table(cameras, width), parameter_table(self.grid[0], width), parameter_table(self.grid[1], width), parameter_table(self.grid[2], width)]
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
            raise ValueError("Set data.split.path to the file written by badger critic-split.")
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
        """``preprocess_batch`` already moves tensors to the model device."""
        return True

    def preprocess_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Check shapes and normalize the latents, robot state, actions and task ids of a batch."""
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
        """Value logits and probabilities, the readout token and the future-latent prediction."""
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
        """Value-critic metrics plus normalized and support-normalized return MAE."""
        return {**super().compute_metrics(batch, outputs), **self.return_error_metrics(batch, outputs)}

    def _group_learning_rates(self, optimizer_config: Mapping[str, Any]) -> dict[str, float]:
        return {"critic": float(optimizer_config.get("learning_rate", 3.0e-4))}

    def _parameter_group(self, name: str) -> str:
        return "critic"
