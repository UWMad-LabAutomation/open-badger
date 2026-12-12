"""ResNet-18 state-value critic: verl-vla's RECAP value network on the shared critic bases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from open_badger.models.base import ModelRegistry
from open_badger.models.critics.image import ImageCritic
from open_badger.models.critics.reporting import PhaseReporting
from open_badger.models.critics.weighting import SupervisionWeighting

STATE_KEY = "observation.state"


@ModelRegistry.register()
class ResNet18ImageCritic(PhaseReporting, ImageCritic):
    """V(s) from one ImageNet ResNet-18 shared by every camera, plus the robot state.

    Each camera frame is encoded on its own call (so BatchNorm statistics are per camera) to a 512-d pooled
    feature. The camera features and the raw robot state go through ``Linear -> LayerNorm -> GELU`` and a single
    ``Linear`` to ``value.num_bins`` logits. Targets and loss are the shared critic's: cross-entropy against the
    return class, class 0 the best return. The task is not an input. The forward pass runs under bf16 autocast
    (``input.autocast_bf16``) as in verl-vla, and images are resized with plain bilinear interpolation.
    """

    model_name = "resnet18_image_critic"
    default_image_size = 224
    resize_antialias = False

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        """Pretrained ResNet-18 backbone from the configured repo id or path."""
        from transformers import ResNetModel

        checkpoint = checkpoint_config.get("repo_id") or checkpoint_config.get("path")
        if not checkpoint:
            raise ValueError("ResNet18ImageCritic requires `model.checkpoint.repo_id` (or `path`).")
        return ResNetModel.from_pretrained(
            str(checkpoint), revision=checkpoint_config.get("revision"), dtype=self.dtype
        )

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        """Channels of the final stage, which is the width of the pooled feature."""
        return int(encoder.config.hidden_sizes[-1])

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled features of ``[N, 3, H, W]`` images."""
        return self.encoder(pixel_values=pixel_values).pooler_output.flatten(1)

    def build_head(self, features_in: int, value_config: Mapping[str, Any]) -> None:
        """Fusion of the camera features and the robot state, then the value head."""
        input_config = self.config.get("input", {}) or {}
        state_dim = int(((self.config.get("data", {}) or {}).get("features", {}) or {}).get("state_dim") or 0)
        if state_dim < 1:
            raise ValueError("ResNet18ImageCritic requires data.features.state_dim.")
        hidden = int(input_config.get("fusion_hidden_dim", 256))
        self.state_dim = state_dim
        self.autocast_bf16 = bool(input_config.get("autocast_bf16", True))
        self.fusion = nn.Sequential(nn.Linear(features_in + state_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.value_head = self._make_value_head(hidden, value_config)

    def build_network(self) -> None:
        """Build the encoder and heads, then the task list and the evaluation phases."""
        self.task_names = list((self.config.get("input", {}) or {}).get("task_names") or [])
        if not self.task_names:
            raise ValueError("ResNet18ImageCritic needs input.task_names.")
        super().build_network()
        self.fusion.float()
        self.supervision = SupervisionWeighting.from_config(self.config.get("supervision_weighting"), self.task_names)
        self.weight_normalizer = None

    def preprocess_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """The stacked camera pixels plus the robot state ``[batch, state_dim]``."""
        inputs = dict(super().preprocess_batch(batch))
        state = batch.get(STATE_KEY)
        if not torch.is_tensor(state) or state.ndim != 2 or state.shape[1] != self.state_dim:
            raise TypeError(f"{STATE_KEY!r} must be a [batch, {self.state_dim}] tensor.")
        inputs["state"] = state.to(self.device).float()
        return inputs

    def forward(self, inputs: Mapping[str, Any], **kwargs: Any) -> dict[str, torch.Tensor]:
        """Value logits ``[batch, num_bins]`` from ``pixel_values`` ``[batch, cameras, 3, H, W]`` and ``state``."""
        pixels, state = inputs["pixel_values"], inputs["state"]
        if pixels.ndim != 5 or pixels.shape[1] != len(self.image_keys):
            raise ValueError(
                f"{type(self).__name__} expects pixel_values [batch, {len(self.image_keys)}, 3, H, W]."
            )
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.autocast_bf16):
            features = [self.encode(pixels[:, camera]) for camera in range(pixels.shape[1])]
            fused = self.fusion(torch.cat([*features, state.to(features[0].dtype)], dim=-1))
            logits = self.value_head(fused)
        logits = logits.float()
        return {"logits": logits, "probabilities": self.value_softmax(logits)}

    def compute_metrics(self, batch: Any, outputs: Any) -> dict[str, float]:
        """Value-critic metrics plus normalized and support-normalized return MAE."""
        return {**super().compute_metrics(batch, outputs), **self.return_error_metrics(batch, outputs)}

    def training_step(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """The cross-entropy step; evaluation also reports the per-phase errors of the divergence onsets."""
        result = super().training_step(batch)
        if not self.training and self.supervision is not None and self.supervision.onsets:
            with torch.no_grad():
                result["metrics"].update(self._normalize_metrics(self._phase_numerators(batch, result["outputs"])))
        return result

    def _parameter_group(self, name: str) -> str:
        return "encoder" if name.startswith("encoder") else "value_head"
