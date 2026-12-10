"""RECAP distributional value critic on a Qwen3.5 vision-language backbone."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from open_badger.models.base import ModelRegistry
from open_badger.models.critics.base import ValueCritic

if TYPE_CHECKING:
    from open_badger.data.schema import DatasetMetadata


@ModelRegistry.register(aliases=("recap_value_critic",))
class RECAPCritic(ValueCritic):
    """Distributional RECAP value critic on a Qwen3.5 vision-language backbone.

    The head predicts a categorical distribution over ``value.num_bins`` return
    classes (class 0 is the best return, see ``open_badger.data.returns``) and is
    trained with cross-entropy against the labels in ``return_class``.
    """

    model_name = "recap_critic"
    hidden_size = 2048
    # Language-model linear layers adapted by the ``lora`` strategy (the vision tower and
    # projector are never adapted). The tiny in_proj_a/in_proj_b gates are left alone.
    default_lora_targets = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    default_prompt = (
        "Task: {task}\n{timestep}\n{state}\n{actions}\nEstimate how well the task is progressing."
    )
    state_key = "observation.state"
    action_key = "action"
    timestep_key = "frame_index"

    def build_network(self) -> None:
        """Load the Qwen backbone and processor, add the value head and apply the fine-tuning strategy."""
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "RECAPCritic requires transformers>=5 with AutoModelForImageTextToText; "
                "install the project's model dependencies."
            ) from exc

        model_config = self.config.get("model", self.config) or {}
        data_config = self.config.get("data", {}) or {}
        value_config = self.config.get("value", {}) or {}
        input_config = self.config.get("input", {}) or {}
        finetuning = self.config.get("finetuning", {}) or {}
        strategy_name = str(finetuning.get("selected_strategy", "full_finetune"))
        strategy_config = (finetuning.get("strategies", {}) or {}).get(strategy_name)
        if not isinstance(strategy_config, Mapping):
            raise KeyError(f"Unknown critic fine-tuning strategy {strategy_name!r}.")
        self.strategy = strategy_name
        # full: every backbone weight trains; lora: LoRA adapters on the language model with
        # the vision tower and projector frozen; head: only the value head trains.
        self.train_mode = str(strategy_config.get("train_mode", "full"))
        if self.train_mode not in {"full", "lora", "head"}:
            raise ValueError(
                f"Critic strategy train_mode must be full, lora or head, got {self.train_mode!r}."
            )

        checkpoint_config = model_config.get("checkpoint", {}) or {}
        if isinstance(checkpoint_config, Mapping):
            checkpoint = checkpoint_config.get("repo_id") or checkpoint_config.get("path")
            revision = checkpoint_config.get("revision")
        else:
            checkpoint, revision = checkpoint_config, None
        if checkpoint is None:
            raise ValueError(
                "RECAPCritic requires `model.checkpoint.repo_id` (or `model.checkpoint.path`)."
            )

        self.image_keys = list(
            (data_config.get("features", {}) or {}).get("image_keys") or []
        )
        if not self.image_keys:
            raise ValueError("RECAPCritic requires data.features.image_keys.")
        self.num_value_bins = int(value_config.get("num_bins", 201))
        image_size = input_config.get("image_size")
        self.image_size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
        self.prompt = str(input_config.get("prompt", self.default_prompt))
        # Robot state and the executed action chunk are written into the prompt as text
        # (quantized integers), so the backbone attends over them jointly with the images.
        # With actions the critic estimates Q(o, a); without, the state-only value V(o).
        self.use_state = bool(input_config.get("use_state", True))
        self.use_actions = bool(input_config.get("use_actions", True))
        # Elapsed frame number in the episode (the batch's frame_index), written into the prompt.
        self.use_timestep = bool(input_config.get("use_timestep", False))
        self.num_levels = int(input_config.get("num_levels", 256))
        if self.num_levels < 2:
            raise ValueError("input.num_levels must be at least two.")
        self.action_horizon = int(
            (data_config.get("sampling", {}) or {}).get("action_horizon", 0)
        )
        if self.use_actions and self.action_horizon < 1:
            raise ValueError(
                "input.use_actions requires data.sampling.action_horizon >= 1 so batches "
                "carry the action chunk being scored."
            )
        for enabled, placeholder, option in (
            (self.use_state, "{state}", "use_state"),
            (self.use_actions, "{actions}", "use_actions"),
            (self.use_timestep, "{timestep}", "use_timestep"),
        ):
            if enabled and placeholder not in self.prompt:
                raise ValueError(
                    f"input.{option} is enabled but input.prompt has no {placeholder} placeholder."
                )
        self._quantile_ranges: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self.processor = AutoProcessor.from_pretrained(str(checkpoint), revision=revision)
        pretrained_model = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), revision=revision, dtype=self.dtype
        )
        backbone = getattr(pretrained_model, "model", None)
        if not isinstance(backbone, nn.Module):
            raise TypeError(
                "RECAPCritic requires a conditional vision-language model exposing "
                "its backbone as `.model`."
            )
        text_config = getattr(pretrained_model.config, "text_config", pretrained_model.config)
        configured_hidden_size = getattr(text_config, "hidden_size", None)
        if configured_hidden_size is not None and configured_hidden_size != self.hidden_size:
            raise ValueError(
                f"RECAPCritic requires a {self.hidden_size}-wide backbone, got "
                f"{configured_hidden_size}."
            )
        if bool(strategy_config.get("gradient_checkpointing", False)) and self.train_mode != "head":
            pretrained_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(pretrained_model, "lm_head"):
            del pretrained_model.lm_head

        self.backbone = backbone
        self.value_head = self._make_value_head(self.hidden_size, value_config)
        self.value_softmax = nn.Softmax(dim=-1)
        self.to(device=self.device, dtype=self.dtype)
        # The head is tiny and freshly initialized: keep it (and its updates) in fp32.
        self.value_head.float()
        self.backbone.requires_grad_(self.train_mode == "full")
        if self.train_mode == "lora":
            self._apply_lora(finetuning.get("lora", {}) or {})

    def _apply_lora(self, lora_config: Mapping[str, Any]) -> None:
        """Freeze the backbone and add LoRA adapters to the language model's linear layers."""
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError("The lora strategy requires peft (the `lora` extra).") from exc

        names = [str(n) for n in lora_config.get("target_modules") or self.default_lora_targets]
        self.backbone.requires_grad_(False)
        peft_config = LoraConfig(
            r=int(lora_config.get("rank", 64)),
            lora_alpha=int(lora_config.get("alpha", 16)),
            lora_dropout=float(lora_config.get("dropout", 0.05)),
            bias="none",
            # Full-match regex: only modules under the language model, never the vision tower.
            target_modules=rf".*language_model\..*\.({'|'.join(map(re.escape, names))})",
        )
        # peft keeps the adapters in fp32 while the frozen base stays in the model dtype.
        self.backbone = get_peft_model(self.backbone, peft_config)

    @property
    def preprocessor_handles_device(self) -> bool:
        """``preprocess_batch`` already moves tensors to the model device."""
        return True

    def configure_dataset(
        self,
        metadata: DatasetMetadata,
        *,
        native_metadata: Any | None = None,
    ) -> None:
        """Read q01/q99 ranges used to quantize state and actions into prompt text."""
        needed = []
        if self.use_state:
            needed.append(self.state_key)
        if self.use_actions:
            needed.append(self.action_key)
        stats = metadata.stats or {}
        self._quantile_ranges = {}
        for key in needed:
            feature_stats = stats.get(key)
            if not isinstance(feature_stats, Mapping) or any(
                feature_stats.get(name) is None for name in ("q01", "q99")
            ):
                raise ValueError(
                    f"The critic needs q01/q99 statistics for {key!r}; run "
                    "scripts/prepare_dataset.py to compute them."
                )
            low = torch.as_tensor(feature_stats["q01"], dtype=torch.float32).reshape(-1)
            high = torch.as_tensor(feature_stats["q99"], dtype=torch.float32).reshape(-1)
            self._quantile_ranges[key] = (low, high)

    def _quantize(self, key: str, values: torch.Tensor) -> torch.Tensor:
        """Map values to integer levels in ``[0, num_levels - 1]`` over the key's q01..q99."""
        if key not in self._quantile_ranges:
            raise RuntimeError(
                "The critic's state/action ranges are not configured; call configure_dataset()."
            )
        low, high = self._quantile_ranges[key]
        if values.shape[-1] != low.shape[0]:
            raise ValueError(
                f"{key!r} has {values.shape[-1]} dimensions, expected {low.shape[0]}."
            )
        span = (high - low).clamp_min(1.0e-8)
        unit = ((values.to(torch.float32) - low) / span).clamp(0.0, 1.0)
        return torch.round(unit * (self.num_levels - 1)).to(torch.long)

    def _timestep_texts(self, batch: Mapping[str, Any], batch_size: int) -> list[str]:
        if not self.use_timestep:
            return [""] * batch_size
        steps = batch.get(self.timestep_key)
        if not isinstance(steps, torch.Tensor) or steps.numel() != batch_size:
            raise ValueError(
                f"Critic batches require {self.timestep_key!r} with one value per example."
            )
        return [f"Step: {int(step)}" for step in steps.reshape(-1).tolist()]

    def _state_texts(self, batch: Mapping[str, Any], batch_size: int) -> list[str]:
        if not self.use_state:
            return [""] * batch_size
        state = batch.get(self.state_key)
        if not torch.is_tensor(state) or state.ndim != 2 or state.shape[0] != batch_size:
            raise ValueError(f"Critic batches require {self.state_key!r} with shape [batch, dim].")
        return [
            "State: " + " ".join(map(str, row))
            for row in self._quantize(self.state_key, state).tolist()
        ]

    def _action_texts(self, batch: Mapping[str, Any], batch_size: int) -> list[str]:
        if not self.use_actions:
            return [""] * batch_size
        actions = batch.get(self.action_key)
        if (
            not torch.is_tensor(actions)
            or actions.ndim != 3
            or actions.shape[0] != batch_size
            or actions.shape[1] != self.action_horizon
        ):
            raise ValueError(
                f"Critic batches require {self.action_key!r} with shape "
                f"[batch, {self.action_horizon}, dim]."
            )
        is_pad = batch.get(f"{self.action_key}_is_pad")
        if is_pad is None:
            is_pad = torch.zeros(actions.shape[:2], dtype=torch.bool)
        is_pad = torch.as_tensor(is_pad, dtype=torch.bool)
        if is_pad.shape != actions.shape[:2]:
            raise ValueError(f"{self.action_key}_is_pad must have shape [batch, horizon].")
        levels = self._quantize(self.action_key, actions).tolist()
        pads = is_pad.tolist()
        return [
            "Actions:\n"
            + "\n".join(
                f"{step}: " + ("pad" if pads[i][step] else " ".join(map(str, row)))
                for step, row in enumerate(levels[i])
            )
            for i in range(batch_size)
        ]

    def _camera_images(self, batch: Mapping[str, Any]) -> list[list[Any]]:
        """Per-example lists of HWC uint8 arrays, one per configured camera."""
        per_camera = []
        for key in self.image_keys:
            frames = batch.get(key)
            if not torch.is_tensor(frames) or frames.ndim != 4:
                raise TypeError(f"Camera input {key!r} must be a [batch, 3, H, W] tensor.")
            if frames.dtype != torch.uint8:
                frames = frames.to(torch.float32)
                if self.image_size is not None:
                    frames = nn.functional.interpolate(
                        frames,
                        size=self.image_size,
                        mode="bilinear",
                        antialias=True,
                        align_corners=False,
                    )
                frames = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            elif self.image_size is not None:
                frames = nn.functional.interpolate(
                    frames.to(torch.float32),
                    size=self.image_size,
                    mode="bilinear",
                    antialias=True,
                    align_corners=False,
                ).round().to(torch.uint8)
            per_camera.append(frames.permute(0, 2, 3, 1).cpu().numpy())
        batch_size = per_camera[0].shape[0]
        return [[camera[i] for camera in per_camera] for i in range(batch_size)]

    def preprocess_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Format cameras and task text with Qwen3.5's chat template and processor."""
        if not isinstance(batch, Mapping):
            raise TypeError("RECAPCritic expects a mapping batch.")
        images_by_example = self._camera_images(batch)
        tasks = batch.get("task")
        if isinstance(tasks, str):
            tasks = [tasks] * len(images_by_example)
        if tasks is None or len(tasks) != len(images_by_example):
            raise ValueError("RECAPCritic batches require one 'task' string per example.")

        batch_size = len(images_by_example)
        steps = self._timestep_texts(batch, batch_size)
        states = self._state_texts(batch, batch_size)
        actions = self._action_texts(batch, batch_size)
        texts = []
        for task, step, state, action in zip(tasks, steps, states, actions, strict=True):
            prompt = self.prompt.format(task=task, timestep=step, state=state, actions=action)
            prompt = re.sub(r"\n{2,}", "\n", prompt).strip()
            content = [{"type": "image"} for _ in self.image_keys]
            content.append({"type": "text", "text": prompt})
            texts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        flat_images = [image for images in images_by_example for image in images]
        inputs = self.processor(
            text=texts, images=flat_images, return_tensors="pt", padding=True
        )
        prepared = {}
        for key, value in inputs.items():
            value = value.to(self.device)
            prepared[key] = value.to(self.dtype) if key == "pixel_values" else value
        return prepared

    def forward(
        self,
        inputs: Mapping[str, Any],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Return value logits and their normalized distribution over return classes."""
        if not isinstance(inputs, Mapping):
            raise TypeError("RECAPCritic.forward() expects a VLM input mapping.")
        model_inputs = dict(inputs)
        attention_mask = model_inputs.get("attention_mask")
        kwargs.setdefault("return_dict", True)
        outputs = self.backbone(**model_inputs, **kwargs)
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != 3:
            raise TypeError("RECAPCritic backbone must return [batch, sequence, hidden] states.")
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"RECAPCritic backbone returned hidden size {hidden_states.shape[-1]}, "
                f"expected {self.hidden_size}."
            )

        if attention_mask is None:
            pooled = hidden_states[:, -1]
        else:
            if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
                raise ValueError("RECAPCritic attention_mask must have shape [batch, sequence].")
            if attention_mask.shape != hidden_states.shape[:2]:
                raise ValueError(
                    "RECAPCritic attention_mask shape must match the backbone batch "
                    "and sequence dimensions."
                )
            positions = torch.arange(
                attention_mask.shape[1],
                device=attention_mask.device,
            ).expand_as(attention_mask)
            last_valid_positions = positions.masked_fill(attention_mask == 0, -1).amax(dim=1)
            if bool((last_valid_positions < 0).any()):
                raise ValueError("RECAPCritic received an example with no unmasked tokens.")
            pooled = hidden_states[
                torch.arange(hidden_states.shape[0], device=hidden_states.device),
                last_valid_positions.to(device=hidden_states.device),
            ]

        logits = self.value_head(pooled.float())
        return {"logits": logits, "probabilities": self.value_softmax(logits)}

    def _group_learning_rates(self, optimizer_config: Mapping[str, Any]) -> dict[str, float]:
        """Separate rates for the language model, LoRA adapters, vision tower and head."""
        base = float(optimizer_config.get("learning_rate", 1.0e-5))
        return {
            "language": base,
            "lora": float(optimizer_config.get("lora_learning_rate", base)),
            "vision": float(optimizer_config.get("vision_learning_rate", base)),
            "value_head": float(optimizer_config.get("value_head_learning_rate", base)),
        }

    def _parameter_group(self, name: str) -> str:
        if name.startswith("value_head"):
            return "value_head"
        if "lora_A" in name or "lora_B" in name:
            return "lora"
        if "visual" in name.split("."):
            return "vision"
        return "language"

    def _partial_artifact_name(self) -> str:
        return "lora.safetensors" if self.train_mode == "lora" else "value_head.safetensors"
