"""Image value critics: the base of the critics that read pixels directly, and the ResNet-18 state-value critic
(verl-vla's RECAP value network)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from open_badger.models.base import ModelRegistry
from open_badger.models.critics.base import PhaseReporting, ValueCritic
from open_badger.models.critics.weighting import SupervisionWeighting


class ImageCritic(ValueCritic):
    """Value critic on a pure image encoder (no language input).

    Each configured camera is resized and normalized, encoded to one pooled feature vector,
    and the camera vectors are concatenated into a single linear ``value_head`` producing
    ``value.num_bins`` logits. Strategies: ``full`` trains the encoder and head; ``head``
    freezes the encoder. Robot state, actions and the task text are not inputs.
    """

    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)
    default_image_size = 224
    # Antialiased bilinear resizing, unless a reproduction needs the plain interpolation of its source.
    resize_antialias = True
    strategy_modes = ("full", "head")

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        """Return the pretrained encoder module."""
        raise NotImplementedError(f"{type(self).__name__} must implement load_encoder().")

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        """Width of the pooled feature vector :meth:`encode` returns for one camera."""
        raise NotImplementedError(f"{type(self).__name__} must implement camera_feature_dim().")

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Pool ``[N, 3, H, W]`` normalized images into ``[N, camera_feature_dim]`` features."""
        raise NotImplementedError(f"{type(self).__name__} must implement encode().")

    def build_head(self, features_in: int, value_config: Mapping[str, Any]) -> None:
        """Create ``self.value_head`` (and any layers before it) on the ``features_in`` concatenated camera features."""
        self.value_head = self._make_value_head(features_in, value_config)

    def build_network(self) -> None:
        """Load the encoder, apply the strategy's freezing and build the value head."""
        data_config = self.config.get("data", {}) or {}
        value_config = self.config.get("value", {}) or {}
        input_config = self.config.get("input", {}) or {}
        finetuning = self.config.get("finetuning", {}) or {}
        strategy_name = str(finetuning.get("selected_strategy", "full_finetune"))
        strategy_config = (finetuning.get("strategies", {}) or {}).get(strategy_name)
        if not isinstance(strategy_config, Mapping):
            raise KeyError(f"Unknown critic fine-tuning strategy {strategy_name!r}.")
        self.strategy = strategy_name
        self.train_mode = str(strategy_config.get("train_mode", "full"))
        if self.train_mode not in self.strategy_modes:
            raise ValueError(
                f"{type(self).__name__} supports train_mode {' or '.join(self.strategy_modes)}, "
                f"got {self.train_mode!r}."
            )

        self.image_keys = list((data_config.get("features", {}) or {}).get("image_keys") or [])
        if not self.image_keys:
            raise ValueError(f"{type(self).__name__} requires data.features.image_keys.")
        self.num_value_bins = int(value_config.get("num_bins", 201))
        image_size = input_config.get("image_size") or [self.default_image_size] * 2
        self.image_size = (int(image_size[0]), int(image_size[1]))

        model_config = self.config.get("model", self.config) or {}
        checkpoint_config = model_config.get("checkpoint", {}) or {}
        if not isinstance(checkpoint_config, Mapping) or not checkpoint_config:
            raise ValueError(f"{type(self).__name__} requires a model.checkpoint mapping.")
        self.encoder = self.load_encoder(checkpoint_config)
        feature_dim = self.camera_feature_dim(self.encoder)
        self.build_head(len(self.image_keys) * feature_dim, value_config)
        self.value_softmax = nn.Softmax(dim=-1)
        self.register_buffer(
            "_image_mean", torch.tensor(self.image_mean).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_image_std", torch.tensor(self.image_std).view(1, 3, 1, 1), persistent=False
        )
        self.to(device=self.device, dtype=self.dtype)
        self.value_head.float()
        self.encoder.requires_grad_(self.train_mode == "full")

    @property
    def preprocessor_handles_device(self) -> bool:
        """``preprocess_batch`` already moves tensors to the model device."""
        return True

    def preprocess_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Stack the cameras into ``pixel_values`` of shape ``[batch, cameras, 3, H, W]``."""
        if not isinstance(batch, Mapping):
            raise TypeError(f"{type(self).__name__} expects a mapping batch.")
        cameras = []
        for key in self.image_keys:
            frames = batch.get(key)
            if not torch.is_tensor(frames) or frames.ndim != 4:
                raise TypeError(f"Camera input {key!r} must be a [batch, 3, H, W] tensor.")
            frames = frames.to(self.device)
            frames = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()
            if tuple(frames.shape[-2:]) != self.image_size:
                frames = nn.functional.interpolate(
                    frames, size=self.image_size, mode="bilinear", antialias=self.resize_antialias,
                    align_corners=False,
                )
            frames = (frames.clamp(0.0, 1.0) - self._image_mean) / self._image_std
            cameras.append(frames)
        return {"pixel_values": torch.stack(cameras, dim=1).to(self.dtype)}

    def forward(self, inputs: Mapping[str, Any], **kwargs: Any) -> dict[str, torch.Tensor]:
        """Value logits ``[batch, num_bins]`` from ``pixel_values`` of shape ``[batch, cameras, 3, H, W]``."""
        pixels = inputs["pixel_values"] if isinstance(inputs, Mapping) else None
        if (
            not torch.is_tensor(pixels)
            or pixels.ndim != 5
            or pixels.shape[1] != len(self.image_keys)
        ):
            raise ValueError(
                f"{type(self).__name__} expects pixel_values [batch, {len(self.image_keys)}, 3, H, W]."
            )
        batch_size, cameras = pixels.shape[:2]
        features = self.encode(pixels.flatten(0, 1))
        if features.ndim != 2 or features.shape[0] != batch_size * cameras:
            raise TypeError(f"{type(self).__name__}.encode() must return [images, features].")
        logits = self.value_head(features.reshape(batch_size, -1).float())
        return {"logits": logits, "probabilities": self.value_softmax(logits)}

    def _group_learning_rates(self, optimizer_config: Mapping[str, Any]) -> dict[str, float]:
        base = float(optimizer_config.get("learning_rate", 1.0e-5))
        return {
            "encoder": base,
            "value_head": float(optimizer_config.get("value_head_learning_rate", base)),
        }

    def _parameter_group(self, name: str) -> str:
        return "value_head" if name.startswith("value_head") else "encoder"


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
