"""Value critics on pure image encoders (DINOv2, V-JEPA 2.1) that read pixels directly."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from open_badger.models.base import ModelRegistry
from open_badger.models.critics.base import ValueCritic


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


@ModelRegistry.register()
class DINOv2ImageCritic(ImageCritic):
    """Value critic on DINOv2 (ViT-S/14, about 22M parameters).

    Pooling is the CLS token concatenated with the mean of the patch tokens (2 x 384 per
    camera), read after the encoder's final LayerNorm. Image sizes must be multiples of 14.
    """

    model_name = "dinov2_image_critic"
    default_image_size = 224

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        """Pretrained DINOv2 backbone from the configured repo id or path."""
        from transformers import Dinov2Model

        checkpoint = checkpoint_config.get("repo_id") or checkpoint_config.get("path")
        if not checkpoint:
            raise ValueError("DINOv2ImageCritic requires `model.checkpoint.repo_id` (or `path`).")
        return Dinov2Model.from_pretrained(
            str(checkpoint), revision=checkpoint_config.get("revision"), dtype=self.dtype
        )

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        """Class token plus mean patch token: twice the hidden size."""
        return 2 * int(encoder.config.hidden_size)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Class token concatenated with the mean patch token."""
        hidden = self.encoder(pixel_values=pixel_values).last_hidden_state
        return torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=-1)


@ModelRegistry.register()
class VJEPAImageCritic(ImageCritic):
    """Value critic on the V-JEPA 2.1 ViT-B encoder (about 80M parameters).

    Each camera frame goes through the encoder's single-image path (a one-frame clip), and its
    patch tokens, read after the final LayerNorm, are mean-pooled (768 per camera).
    """

    model_name = "vjepa_image_critic"
    default_image_size = 384

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        """Frozen-weight V-JEPA 2.1 encoder (see ``open_badger.models.vjepa``)."""
        from open_badger.models.vjepa import load_vjepa2_1_encoder

        return load_vjepa2_1_encoder(checkpoint_config)

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        """Width of the encoder's patch tokens."""
        return int(encoder.embed_dim)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Mean patch token of a one-frame clip."""
        tokens = self.encoder(pixel_values.unsqueeze(2))
        return tokens.mean(dim=1)
