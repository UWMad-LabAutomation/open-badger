"""Model registry and shared abstractions for policy implementations.

The registry is intentionally narrow: it resolves a logical model identifier such as
"molmoact2" to a concrete implementation class, while the training/inference layers
remain responsible for backend-specific orchestration.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from open_badger.data.schema import DatasetMetadata


class Model(nn.Module, ABC):
    """Base class shared by all PyTorch policy implementations.

    Child models define how to build their specific backbone and encode Lerobot2
    batches into model inputs/outputs. The trainer works with the generic model
    interface instead of model-specific implementation details.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        self.config = dict(config or {})
        model_config = self.config.get("model", {}) or {}
        runtime_config = self.config.get("runtime", {}) or {}
        self.model_name = (
            self.config.get("name")
            or self.config.get("model_name")
            or model_config.get("name")
            or self.__class__.__name__
        )
        self.device = self._resolve_device(self.config.get("device", runtime_config.get("device")))
        self.dtype = self._resolve_dtype(self.config.get("dtype", runtime_config.get("dtype")))
        self.checkpoint_path = self.config.get("checkpoint") or self.config.get("checkpoint_path")

        self.build_network()

    # cpu is not supported as a default; must have CUDA available
    @staticmethod
    def _resolve_device(value: Any) -> torch.device | str:
        if value is None:
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                raise RuntimeError("No CUDA device available.")
        return torch.device(value) if not isinstance(value, torch.device) else value

    @staticmethod
    def _resolve_dtype(value: Any) -> torch.dtype:
        if value is None:
            return torch.float32

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float64": torch.float64,
            "half": torch.float16,
            "full": torch.float32,
        }

        # support direct torch.dtype instances as well as string representations
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str):
            normalized = value.lower().replace("-", "")
            if normalized in dtype_map:
                return dtype_map[normalized]
        raise ValueError(f"Unsupported dtype config: {value!r}")

    @property
    def name(self) -> str:
        return self.model_name

    @property
    def preprocessor_handles_device(self) -> bool:
        """Whether batch preprocessing also places model inputs on the device."""
        return False

    def configure_dataset(
        self,
        metadata: DatasetMetadata,
        *,
        native_metadata: Any | None = None,
    ) -> None:
        """Configure optional model-specific preprocessing from dataset metadata."""

    def optimizer_parameter_groups(self) -> list[dict[str, Any]]:
        """Return trainable parameters using the default single optimizer group."""
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return [{"params": parameters}] if parameters else []

    def training_checkpoint_artifact(self) -> tuple[str, dict[str, torch.Tensor]]:
        """Return the model artifact filename and tensors required to resume training."""
        return "model.safetensors", dict(self.state_dict())

    def load_training_checkpoint_artifact(
        self,
        artifact_name: str,
        tensors: Mapping[str, torch.Tensor],
    ) -> None:
        if artifact_name != "model.safetensors":
            raise ValueError(f"Unsupported safe-tensor checkpoint artifact: {artifact_name!r}.")
        self.load_state_dict(dict(tensors), strict=True)

    def predict_action_chunk_from_batch(self, batch: Any, **kwargs: Any) -> torch.Tensor:
        """Predict a VLA action chunk from a batch containing observations but no target."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement VLA action-chunk prediction."
        )

    @abstractmethod
    def build_network(self) -> None:
        """Create and attach the actual model modules."""

    @abstractmethod
    def forward(self, inputs: Any, **kwargs: Any) -> Any:
        """Run the model on a single batch or batch-like structure."""

    @abstractmethod
    def preprocess_batch(self, batch: Any) -> Any:
        """Normalize a Lerobot2-like batch into the backend's input contract."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement preprocess_batch().")

    @abstractmethod
    def compute_loss(self, batch: Any, outputs: Any) -> torch.Tensor:
        """Compute the training objective for the given outputs."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement compute_loss().")

    def compute_metrics(self, batch: Any, outputs: Any) -> Mapping[str, Any]:
        """Return scalar diagnostics (for example accuracy) logged as ``train/<name>``.

        Runs without gradients on the same batch and outputs as the loss. Override in
        models that report more than the loss; values must be numbers or one-element
        tensors.
        """
        return {}

    def training_step(self, batch: Any) -> dict[str, Any]:
        """Apply the default training-step workflow for a model-specific policy.

        Returns ``{"loss": scalar tensor, "outputs": ..., "metrics": {name: float}}``,
        the contract the training loop and smoke tests consume.
        """
        inputs = self.preprocess_batch(batch)
        outputs = self(inputs)
        loss = self.compute_loss(batch, outputs)
        with torch.no_grad():
            metrics = self._normalize_metrics(self.compute_metrics(batch, outputs))
        return {"loss": loss, "outputs": outputs, "metrics": metrics}

    @staticmethod
    def _normalize_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
        """Coerce metric values to Python floats, rejecting anything non-scalar."""
        if not isinstance(metrics, Mapping):
            raise TypeError("compute_metrics() must return a mapping of metric names to scalars.")
        normalized: dict[str, float] = {}
        for name, value in metrics.items():
            if torch.is_tensor(value):
                if value.numel() != 1:
                    raise TypeError(f"Metric {name!r} must be a scalar, got shape {tuple(value.shape)}.")
                value = value.detach().float().item()
            if not isinstance(value, (int, float)):
                raise TypeError(f"Metric {name!r} must be a number or scalar tensor.")
            normalized[str(name)] = float(value)
        return normalized

    def eval_step(self, batch: Any) -> dict[str, Any]:
        """Evaluation step. Defaults to the same workflow as training."""
        return self.training_step(batch)

    def set_device(self, device: str | torch.device) -> None:
        self.device = self._resolve_device(device)
        self.to(self.device)

    def set_dtype(self, dtype: str | torch.dtype) -> None:
        self.dtype = self._resolve_dtype(dtype)
        self.to(dtype=self.dtype)

    def load_checkpoint(self, path: str | None = None) -> None:
        checkpoint_path = path or self.checkpoint_path
        if checkpoint_path is None:
            return

        state_dict = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        self.load_state_dict(state_dict, strict=False)

    def save_checkpoint(self, path: str | None = None) -> None:
        checkpoint_path = path or self.checkpoint_path
        if checkpoint_path is None:
            raise ValueError("A checkpoint path must be provided to save a model state.")

        torch.save({"model_state_dict": self.state_dict()}, checkpoint_path)

    def freeze_parameters(self, freeze: bool = True, exclude: set[str] | None = None) -> None:
        exclude = exclude or set()
        for name, parameter in self.named_parameters():
            if name in exclude:
                continue
            parameter.requires_grad = not freeze

    def unfreeze_parameters(self, exclude: set[str] | None = None) -> None:
        self.freeze_parameters(freeze=False, exclude=exclude)

    @staticmethod
    def select_history_window(value: Any, *, history_length: int) -> tuple[Any, Any | None]:
        """Split one example's observation value into (current_frame, full_window).

        Shared across model implementations so frame-stacking is a config toggle
        rather than a per-model reimplementation. `history_length=1` is the
        Markovian default: `value` is a single frame and `full_window` is `None`.
        `history_length>1` expects `value` as a sequence of that many frames
        ordered oldest-to-newest; the most recent frame is `current_frame`.
        """
        if history_length == 1:
            return value, None
        if len(value) != history_length:
            raise ValueError(f"Expected {history_length} stacked frames, got {len(value)}.")
        return value[-1], value


class MolmoAct2(Model):
    """Open Badger adapter around the official LeRobot MolmoAct2 policy."""

    model_name = "molmoact2"

    def build_network(self) -> None:
        try:
            from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
            from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
            from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
        except ImportError as exc:
            raise ImportError(
                "MolmoAct2 requires the official LeRobot MolmoAct2 policy. "
                "Build the Docker image or install the pinned lerobot[molmoact2] dependency."
            ) from exc

        model_cfg = self.config.get("model", self.config) or {}
        data_cfg = self.config.get("data", {}) or {}
        checkpoint_cfg = model_cfg.get("checkpoint", {}) or {}
        runtime_cfg = self.config.get("runtime", {}) or {}
        inference_cfg = self.config.get("inference", {}) or {}
        finetuning_cfg = self.config.get("finetuning", {}) or {}
        strategy_name = str(finetuning_cfg.get("selected_strategy", "lora"))
        action_expert_only = bool(finetuning_cfg.get("action_expert_only", False))
        strategies = finetuning_cfg.get("strategies", {}) or {}
        strategy_cfg = strategies.get(strategy_name)
        if not isinstance(strategy_cfg, dict):
            raise KeyError(
                f"Unknown MolmoAct2 fine-tuning strategy {strategy_name!r}. "
                f"Available strategies: {', '.join(sorted(strategies)) or 'none'}."
            )
        training_cfg = {key: value for key, value in finetuning_cfg.items() if key != "strategies"}
        training_cfg.update(strategy_cfg)
        if action_expert_only:
            training_cfg["train_mode_vlm"] = "freeze"
        data_features_cfg = data_cfg.get("features", {}) or {}
        data_sampling_cfg = data_cfg.get("sampling", {}) or {}
        data_embodiment_cfg = data_cfg.get("embodiment", {}) or {}
        data_text_cfg = data_cfg.get("text", {}) or {}

        repo_id = checkpoint_cfg.get("repo_id", "allenai/MolmoAct2")
        revision = checkpoint_cfg.get("revision")
        training_lora_cfg = training_cfg.get("lora", {}) or {}
        training_optimizer_cfg = training_cfg.get("optimizer", {}) or {}
        training_scheduler_cfg = training_cfg.get("scheduler", {}) or {}
        normalization_cfg = data_cfg.get("normalization", {}) or {}

        normalization_mapping = {
            "VISUAL": NormalizationMode[str(normalization_cfg.get("visual", "identity")).upper()],
            "STATE": NormalizationMode[str(normalization_cfg.get("state", "quantiles")).upper()],
            "ACTION": NormalizationMode[str(normalization_cfg.get("action", "quantiles")).upper()],
        }

        self.norm_tag = inference_cfg.get("norm_tag")
        self.action_mode = training_cfg.get("action_mode", "continuous")
        self.image_keys = list(data_features_cfg.get("image_keys") or [])
        if not self.image_keys:
            raise ValueError(
                "MolmoAct2 requires data.features.image_keys so the official LeRobot "
                "policy can build its visual input features."
            )
        self.n_action_steps = inference_cfg.get("n_action_steps")
        self.num_flow_matching_steps = int(
            training_cfg.get("flow_matching_steps", inference_cfg.get("flow_matching_steps", 8))
        )
        self.action_dim = int(data_features_cfg.get("action_dim") or model_cfg.get("max_action_dim", 32))
        self.max_action_dim = int(model_cfg.get("max_action_dim", 32))
        self.action_horizon = int(data_sampling_cfg.get("action_horizon", 1))
        max_action_horizon = int(
            model_cfg.get("max_action_horizon", 30)
        )
        if self.action_horizon < 1 or self.action_horizon > max_action_horizon:
            raise ValueError(
                "`data.sampling.action_horizon` must be between 1 and the checkpoint "
                f"maximum ({max_action_horizon}), got {self.action_horizon}."
            )
        if self.n_action_steps is None:
            self.n_action_steps = self.action_horizon
        if int(self.n_action_steps) > self.action_horizon:
            raise ValueError(
                "`inference.n_action_steps` cannot exceed `data.sampling.action_horizon`."
            )
        self.history_length = int(data_sampling_cfg.get("observation_history_steps", 1))
        if self.history_length < 1:
            raise ValueError("`data.sampling.observation_history_steps` must be >= 1.")
        # LeRobot marks action steps past the episode end (clamped copies of the
        # final action) in `action_is_pad`. Exclude them from the flow-matching loss.
        self.mask_action_horizon_padding = bool(
            training_cfg.get("mask_action_horizon_padding", True)
        )

        state_dim = int(data_features_cfg.get("state_dim") or 0)
        self.state_dim = state_dim
        input_features = {
            key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
            for key in self.image_keys
        }
        input_features["observation.state"] = PolicyFeature(
            type=FeatureType.STATE,
            shape=(state_dim,),
        )
        output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        }

        policy_config = MolmoAct2Config(
            checkpoint_path=repo_id,
            checkpoint_revision=revision,
            checkpoint_force_download=bool(checkpoint_cfg.get("force_download", False)),
            n_obs_steps=self.history_length,
            chunk_size=self.action_horizon,
            n_action_steps=int(self.n_action_steps),
            action_mode=self.action_mode,
            inference_action_mode=inference_cfg.get("inference_action_mode", "continuous"),
            norm_tag=self.norm_tag,
            setup_type=str(data_embodiment_cfg.get("setup_type", "")),
            control_mode=str(data_embodiment_cfg.get("control_mode", "")),
            image_keys=self.image_keys,
            normalize_language=bool(data_text_cfg.get("normalize_language", True)),
            normalize_gripper=bool(data_embodiment_cfg.get("normalize_gripper", False)),
            add_setup_tokens=bool(inference_cfg.get("add_setup_tokens", True)),
            add_control_tokens=bool(inference_cfg.get("add_control_tokens", True)),
            max_sequence_length=inference_cfg.get("max_sequence_length"),
            num_flow_timesteps=self.num_flow_matching_steps,
            flow_matching_cutoff=float(training_cfg.get("flow_matching_cutoff", 1.0)),
            flow_matching_time_offset=float(training_cfg.get("flow_matching_time_offset", 0.001)),
            flow_matching_time_scale=float(training_cfg.get("flow_matching_time_scale", 0.999)),
            flow_matching_beta_alpha=float(training_cfg.get("flow_matching_beta_alpha", 1.0)),
            flow_matching_beta_beta=float(training_cfg.get("flow_matching_beta_beta", 1.5)),
            mask_action_dim_padding=bool(training_cfg.get("mask_action_dim_padding", True)),
            expected_max_action_dim=int(model_cfg.get("max_action_dim", 32)),
            model_dtype=str(runtime_cfg.get("dtype", "bfloat16")),
            train_mode_vlm=training_cfg.get("train_mode_vlm", "lora"),
            lora_rank=int(training_lora_cfg.get("rank", 64)),
            lora_alpha=int(training_lora_cfg.get("alpha", 16)),
            lora_dropout=float(training_lora_cfg.get("dropout", 0.05)),
            lora_bias=str(training_lora_cfg.get("bias", "none")),
            enable_knowledge_insulation=bool(training_cfg.get("enable_knowledge_insulation", False)),
            freeze_embedding=bool(training_cfg.get("freeze_embedding", True)),
            gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", False)),
            llm_residual_dropout=float(training_cfg.get("llm_residual_dropout", 0.1)),
            optimizer_lr=float(
                training_optimizer_cfg.get(
                    "language_learning_rate",
                    training_optimizer_cfg.get("learning_rate", 1.0e-5),
                )
            ),
            optimizer_vit_lr=float(training_optimizer_cfg.get("vision_learning_rate", 5.0e-6)),
            optimizer_connector_lr=float(training_optimizer_cfg.get("connector_learning_rate", 5.0e-6)),
            optimizer_action_expert_lr=float(
                training_optimizer_cfg.get("action_expert_learning_rate", 5.0e-5)
            ),
            optimizer_betas=tuple(training_optimizer_cfg.get("betas", [0.9, 0.95])),
            optimizer_eps=float(training_optimizer_cfg.get("eps", 1.0e-6)),
            optimizer_weight_decay=float(training_optimizer_cfg.get("weight_decay", 0.0)),
            optimizer_grad_clip_norm=float(training_optimizer_cfg.get("grad_clip_norm", 1.0)),
            scheduler_warmup_steps=int(training_scheduler_cfg.get("warmup_steps", 200)),
            scheduler_decay_steps=training_scheduler_cfg.get("decay_steps"),
            scheduler_decay_lr=float(training_scheduler_cfg.get("decay_learning_rate", 1.0e-6)),
            normalization_mapping=normalization_mapping,
            num_inference_steps=inference_cfg.get("num_inference_steps"),
            enable_inference_cuda_graph=bool(inference_cfg.get("enable_inference_cuda_graph", False)),
            per_episode_seed=bool(inference_cfg.get("per_episode_seed", False)),
            eval_seed=inference_cfg.get("eval_seed"),
            input_features=input_features,
            output_features=output_features,
            device=str(self.device),
        )
        self.policy = MolmoAct2Policy(policy_config)
        self.policy.to(self.device)
        self.preprocessor = None
        self.postprocessor = None
        self._configured_dataset_metadata: DatasetMetadata | None = None
        self._configured_native_metadata: Any | None = None

    @property
    def preprocessor_handles_device(self) -> bool:
        return True

    def configure_dataset(
        self,
        metadata: DatasetMetadata,
        *,
        native_metadata: Any | None = None,
    ) -> None:
        """Build LeRobot's MolmoAct2 input pipeline using this dataset's stats."""
        if (
            self.preprocessor is not None
            and self._configured_dataset_metadata is metadata
            and self._configured_native_metadata is native_metadata
        ):
            return

        action_feature = metadata.action_feature
        if (
            action_feature is not None
            and action_feature.shape
            and self.action_dim < action_feature.shape[-1]
        ):
            raise ValueError(
                f"Configured action_dim={self.action_dim} is smaller than dataset "
                f"action dimension {action_feature.shape[-1]}."
            )
        state_feature = metadata.state_feature
        if (
            state_feature is not None
            and state_feature.shape
            and self.state_dim != state_feature.shape[-1]
        ):
            raise ValueError(
                f"Configured state_dim={self.state_dim} does not match dataset "
                f"state dimension {state_feature.shape[-1]}; build the model with "
                "dataset metadata so feature dimensions can be inferred."
            )
        missing_cameras = set(self.image_keys).difference(metadata.camera_keys)
        if missing_cameras:
            raise ValueError(
                f"Configured image keys are missing from the dataset: {sorted(missing_cameras)}."
            )

        if metadata.stats is None and self.norm_tag is None:
            normalization = getattr(self.policy.config, "normalization_mapping", {})
            required_stats = {
                "STATE": "observation.state",
                "ACTION": "action",
            }
            for mode_key, feature_key in required_stats.items():
                mode = normalization.get(mode_key)
                mode_name = getattr(mode, "name", str(mode)).upper()
                if mode_name not in {"IDENTITY", "NONE"}:
                    raise ValueError(
                        f"Dataset statistics for {feature_key!r} are required by the "
                        "configured MolmoAct2 normalization."
                    )

        from lerobot.policies import make_pre_post_processors

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            dataset_stats=metadata.stats,
            dataset_meta=native_metadata,
        )
        self._configured_dataset_metadata = metadata
        self._configured_native_metadata = native_metadata

    def preprocess_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Use the official LeRobot pipeline to prepare a supervised training batch."""
        return self._preprocess_batch(batch, require_action=True)

    def preprocess_observation_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Prepare observations for action prediction without a supervised target."""
        return self._preprocess_batch(batch, require_action=False)

    def _preprocess_batch(
        self,
        batch: Mapping[str, Any],
        *,
        require_action: bool,
    ) -> Mapping[str, Any]:
        if not isinstance(batch, Mapping):
            raise TypeError("MolmoAct2 expects a mapping batch.")
        if self.preprocessor is None:
            raise RuntimeError(
                "MolmoAct2 dataset preprocessing is not configured; call "
                "configure_dataset() with the source dataset metadata first."
            )
        if self.history_length != 1:
            raise NotImplementedError(
                "The pinned LeRobot MolmoAct2 policy consumes a single observation frame "
                "(observation_delta_indices is None); set "
                "data.sampling.observation_history_steps to 1."
            )

        prepared = dict(batch)
        state = prepared.get("observation.state")
        if state is None:
            raise KeyError("MolmoAct2 batches require 'observation.state'.")
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        if state_tensor.ndim != 2 or state_tensor.shape[-1] != self.state_dim:
            raise ValueError(
                "Expected observation.state with shape "
                f"[batch, {self.state_dim}], got {tuple(state_tensor.shape)}."
            )
        prepared["observation.state"] = state_tensor

        action = prepared.get("action")
        if action is None:
            if require_action:
                raise KeyError("MolmoAct2 training batches require an 'action' chunk.")
            prepared.pop("action", None)
            prepared.pop("action_is_pad", None)
        else:
            action_tensor = torch.as_tensor(action, dtype=torch.float32)
            if action_tensor.ndim != 3:
                raise ValueError(
                    "Expected action chunks with shape [batch, horizon, action_dim], "
                    f"got {tuple(action_tensor.shape)}."
                )
            if action_tensor.shape[1] != self.action_horizon:
                raise ValueError(
                    f"Action horizon {action_tensor.shape[1]} does not match configured "
                    f"horizon {self.action_horizon}."
                )
            if action_tensor.shape[2] > self.max_action_dim:
                raise ValueError(
                    f"Action dim {action_tensor.shape[2]} exceeds MolmoAct2 maximum "
                    f"{self.max_action_dim}."
                )
            prepared["action"] = action_tensor
            action_is_pad = prepared.get("action_is_pad")
            if action_is_pad is not None:
                action_is_pad = torch.as_tensor(action_is_pad, dtype=torch.bool)
                if action_is_pad.shape != action_tensor.shape[:2]:
                    raise ValueError(
                        "Expected action_is_pad with shape [batch, horizon] = "
                        f"{tuple(action_tensor.shape[:2])}, got {tuple(action_is_pad.shape)}."
                    )
                prepared["action_is_pad"] = action_is_pad

        for image_key in self.image_keys:
            image = prepared.get(image_key)
            if not torch.is_tensor(image):
                raise TypeError(f"Camera input {image_key!r} must be a tensor.")
            if image.dtype == torch.uint8:
                prepared[image_key] = image.to(dtype=torch.float32).div_(255.0)

        processed = self.preprocessor(prepared)
        if not isinstance(processed, Mapping):
            raise TypeError("The official MolmoAct2 preprocessor must return a mapping.")
        action_is_pad = prepared.get("action_is_pad")
        if action_is_pad is not None and self.mask_action_horizon_padding:
            # The pinned packing step always emits an all-False horizon mask, so
            # clamped episode-end actions would be supervised as real targets.
            # Restore LeRobot's mask; the policy then excludes those steps from
            # the loss and from action-expert attention.
            processed = dict(processed)
            target = processed.get("action")
            device = target.device if torch.is_tensor(target) else self.device
            processed["action_horizon_is_pad"] = action_is_pad.to(device=device)
        return processed

    def predict_action_chunk_from_batch(
        self,
        batch: Mapping[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        """Predict a denormalized action chunk from observations without target actions.

        The input contains batched ``observation.state``, configured image feature
        keys, and task text; the action target is optional. The result has shape
        ``[batch, horizon, action_dim]`` in the robot action coordinates.
        """
        inputs = self.preprocess_observation_batch(batch)
        actions = self.forward(inputs, **kwargs)
        if not torch.is_tensor(actions) or actions.ndim != 3:
            raise TypeError("MolmoAct2 prediction must return a [batch, horizon, action_dim] tensor.")
        if actions.shape[0] != inputs["observation.state"].shape[0]:
            raise ValueError("MolmoAct2 prediction batch size does not match the observations.")
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"MolmoAct2 predicted action_dim={actions.shape[-1]}, expected {self.action_dim}."
            )
        return actions

    def optimizer_parameter_groups(self) -> list[dict[str, Any]]:
        """Use LeRobot's groups while honoring Open Badger's configured learning rates."""
        optimizer_config = (
            (self.config.get("finetuning", {}) or {}).get("optimizer", {}) or {}
        )
        learning_rates = {
            "language_backbone": float(
                optimizer_config.get(
                    "language_learning_rate",
                    optimizer_config.get("learning_rate", 1.0e-5),
                )
            ),
            "vision": float(optimizer_config.get("vision_learning_rate", 5.0e-6)),
            "connector": float(optimizer_config.get("connector_learning_rate", 5.0e-6)),
            "action_expert": float(
                optimizer_config.get("action_expert_learning_rate", 5.0e-5)
            ),
        }
        parameter_categories: dict[int, str] = {}
        for name, parameter in self.policy.named_parameters():
            if not parameter.requires_grad:
                continue
            if "action_expert" in name:
                category = "action_expert"
            elif any(part in name for part in ("image_pooling_2d", "image_projector")):
                category = "connector"
            elif any(part in name for part in ("vision", "image_encoder", "vit")):
                category = "vision"
            elif any(part in name for part in ("multi_modal_projector", "connector", "mm_projector")):
                category = "connector"
            else:
                category = "language_backbone"
            parameter_categories[id(parameter)] = category

        groups = self.policy.get_optim_params()
        grouped_ids: list[int] = []
        for group in groups:
            parameters = group.get("params", ())
            categories = {parameter_categories.get(id(parameter)) for parameter in parameters}
            if None in categories or len(categories) != 1:
                raise RuntimeError(
                    "LeRobot optimizer groups do not align with the trainable MolmoAct2 "
                    "parameter categories."
                )
            category = next(iter(categories))
            group["lr"] = learning_rates[category]
            grouped_ids.extend(id(parameter) for parameter in parameters)

        if sorted(grouped_ids) != sorted(parameter_categories):
            raise RuntimeError(
                "LeRobot optimizer groups do not include each trainable MolmoAct2 parameter "
                "exactly once."
            )
        return groups

    def training_checkpoint_artifact(self) -> tuple[str, dict[str, torch.Tensor]]:
        """Save trainable tensors for the selected method and target scope."""
        finetuning = self.config.get("finetuning", {}) or {}
        strategy = str(finetuning.get("selected_strategy", "lora"))
        action_expert_only = bool(finetuning.get("action_expert_only", False)) or (
            strategy == "action_expert_only"
        )
        if action_expert_only:
            artifact_name = "action_expert.safetensors"
        elif strategy == "lora":
            artifact_name = "adapter_model.safetensors"
        elif strategy == "full_finetune":
            return "model.safetensors", dict(self.state_dict())
        else:
            raise ValueError(f"Unsupported MolmoAct2 training strategy: {strategy!r}.")

        trainable_names = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        state = self.state_dict()
        tensors = {name: state[name] for name in trainable_names if name in state}
        if set(tensors) != trainable_names:
            missing = sorted(trainable_names.difference(tensors))
            raise RuntimeError(
                f"Trainable parameters are missing from the MolmoAct2 state dict: {missing}."
            )
        if not tensors:
            raise RuntimeError(f"MolmoAct2 strategy {strategy!r} has no trainable tensors.")
        return artifact_name, tensors

    def load_training_checkpoint_artifact(
        self,
        artifact_name: str,
        tensors: Mapping[str, torch.Tensor],
    ) -> None:
        expected_name, _ = self.training_checkpoint_artifact()
        if artifact_name != expected_name:
            raise ValueError(
                f"Checkpoint artifact {artifact_name!r} does not match the selected "
                f"strategy; expected {expected_name!r}."
            )
        finetuning = self.config.get("finetuning", {}) or {}
        strategy = str(finetuning.get("selected_strategy", "lora"))
        action_expert_only = bool(finetuning.get("action_expert_only", False)) or (
            strategy == "action_expert_only"
        )
        if not action_expert_only and strategy == "full_finetune":
            self.load_state_dict(dict(tensors), strict=True)
            return

        if strategy not in {"lora", "full_finetune", "action_expert_only"}:
            raise ValueError(f"Unsupported MolmoAct2 training strategy: {strategy!r}.")
        expected_names = {
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        }
        if set(tensors) != expected_names:
            missing = sorted(expected_names.difference(tensors))
            unexpected = sorted(set(tensors).difference(expected_names))
            raise ValueError(
                "Checkpoint trainable parameter set does not match this model "
                f"(missing={missing}, unexpected={unexpected})."
            )
        incompatible = self.load_state_dict(dict(tensors), strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"Checkpoint contains unexpected model tensors: {incompatible.unexpected_keys}."
            )

    def forward(self, inputs: Mapping[str, Any], **kwargs: Any) -> torch.Tensor:
        """Delegate inference-time action generation to the official policy."""
        if not isinstance(inputs, Mapping):
            raise TypeError("MolmoAct2.forward() expects an official tensor batch mapping.")
        return self.policy.predict_action_chunk(
            dict(inputs),
            inference_action_mode=kwargs.get("inference_action_mode"),
            num_steps=kwargs.get("num_steps", self.num_flow_matching_steps),
        )

    def training_step(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Delegate training and loss computation to official LeRobot code."""
        prepared_batch = self.preprocess_batch(batch)
        loss, metrics = self.policy(dict(prepared_batch), reduction="mean")
        return {"loss": loss, "metrics": metrics}

    def compute_loss(self, batch: Any, outputs: Any) -> torch.Tensor:
        """Return a loss produced by the official policy forward method."""
        if isinstance(outputs, tuple):
            return outputs[0]
        if torch.is_tensor(outputs):
            return outputs
        raise TypeError("Official MolmoAct2 outputs must be a (loss, metrics) tuple or tensor.")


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


class RECAPValueCritic(ValueCritic):
    """Distributional RECAP value critic on a Qwen3.5 vision-language backbone.

    The head predicts a categorical distribution over ``value.num_bins`` return
    classes (class 0 is the best return, see ``open_badger.data.returns``) and is
    trained with cross-entropy against the labels in ``return_class``.
    """

    model_name = "recap_value_critic"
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
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "RECAPValueCritic requires transformers>=5 with AutoModelForImageTextToText; "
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
                "RECAPValueCritic requires `model.checkpoint.repo_id` (or `model.checkpoint.path`)."
            )

        self.image_keys = list(
            (data_config.get("features", {}) or {}).get("image_keys") or []
        )
        if not self.image_keys:
            raise ValueError("RECAPValueCritic requires data.features.image_keys.")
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
                "RECAPValueCritic requires a conditional vision-language model exposing "
                "its backbone as `.model`."
            )
        text_config = getattr(pretrained_model.config, "text_config", pretrained_model.config)
        configured_hidden_size = getattr(text_config, "hidden_size", None)
        if configured_hidden_size is not None and configured_hidden_size != self.hidden_size:
            raise ValueError(
                f"RECAPValueCritic requires a {self.hidden_size}-wide backbone, got "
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
            raise TypeError("RECAPValueCritic expects a mapping batch.")
        images_by_example = self._camera_images(batch)
        tasks = batch.get("task")
        if isinstance(tasks, str):
            tasks = [tasks] * len(images_by_example)
        if tasks is None or len(tasks) != len(images_by_example):
            raise ValueError("RECAPValueCritic batches require one 'task' string per example.")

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
            raise TypeError("RECAPValueCritic.forward() expects a VLM input mapping.")
        model_inputs = dict(inputs)
        attention_mask = model_inputs.get("attention_mask")
        kwargs.setdefault("return_dict", True)
        outputs = self.backbone(**model_inputs, **kwargs)
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != 3:
            raise TypeError("RECAPValueCritic backbone must return [batch, sequence, hidden] states.")
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"RECAPValueCritic backbone returned hidden size {hidden_states.shape[-1]}, "
                f"expected {self.hidden_size}."
            )

        if attention_mask is None:
            pooled = hidden_states[:, -1]
        else:
            if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
                raise ValueError("RECAPValueCritic attention_mask must have shape [batch, sequence].")
            if attention_mask.shape != hidden_states.shape[:2]:
                raise ValueError(
                    "RECAPValueCritic attention_mask shape must match the backbone batch "
                    "and sequence dimensions."
                )
            positions = torch.arange(
                attention_mask.shape[1],
                device=attention_mask.device,
            ).expand_as(attention_mask)
            last_valid_positions = positions.masked_fill(attention_mask == 0, -1).amax(dim=1)
            if bool((last_valid_positions < 0).any()):
                raise ValueError("RECAPValueCritic received an example with no unmasked tokens.")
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

class ImageEncoderValueCritic(ValueCritic):
    """Value critic on a pure image encoder (no language input).

    Each configured camera is resized and normalized, encoded to one pooled feature vector,
    and the camera vectors are concatenated into a single linear ``value_head`` producing
    ``value.num_bins`` logits. Strategies: ``full`` trains the encoder and head; ``head``
    freezes the encoder. Robot state, actions and the task text are not inputs.
    """

    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)
    default_image_size = 224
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

    def build_network(self) -> None:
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
        self.value_head = self._make_value_head(len(self.image_keys) * feature_dim, value_config)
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
                    frames, size=self.image_size, mode="bilinear", antialias=True,
                    align_corners=False,
                )
            frames = (frames.clamp(0.0, 1.0) - self._image_mean) / self._image_std
            cameras.append(frames)
        return {"pixel_values": torch.stack(cameras, dim=1).to(self.dtype)}

    def forward(self, inputs: Mapping[str, Any], **kwargs: Any) -> dict[str, torch.Tensor]:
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


class DINOv2ValueCritic(ImageEncoderValueCritic):
    """Value critic on DINOv2 (ViT-S/14, about 22M parameters).

    Pooling is the CLS token concatenated with the mean of the patch tokens (2 x 384 per
    camera), read after the encoder's final LayerNorm. Image sizes must be multiples of 14.
    """

    model_name = "dinov2_value_critic"
    default_image_size = 224

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        from transformers import Dinov2Model

        checkpoint = checkpoint_config.get("repo_id") or checkpoint_config.get("path")
        if not checkpoint:
            raise ValueError("DINOv2ValueCritic requires `model.checkpoint.repo_id` (or `path`).")
        return Dinov2Model.from_pretrained(
            str(checkpoint), revision=checkpoint_config.get("revision"), dtype=self.dtype
        )

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        return 2 * int(encoder.config.hidden_size)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(pixel_values=pixel_values).last_hidden_state
        return torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=-1)


class VJEPA21ValueCritic(ImageEncoderValueCritic):
    """Value critic on the V-JEPA 2.1 ViT-B encoder (about 80M parameters).

    Each camera frame goes through the encoder's single-image path (a one-frame clip), and its
    patch tokens, read after the final LayerNorm, are mean-pooled (768 per camera).
    """

    model_name = "vjepa2_value_critic"
    default_image_size = 384

    def load_encoder(self, checkpoint_config: Mapping[str, Any]) -> nn.Module:
        from open_badger.models.vjepa import load_vjepa2_1_encoder

        return load_vjepa2_1_encoder(checkpoint_config)

    def camera_feature_dim(self, encoder: nn.Module) -> int:
        return int(encoder.embed_dim)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(pixel_values.unsqueeze(2))
        return tokens.mean(dim=1)


class ModelRegistry:
    """Factory and registry for concrete model implementations."""

    _registry: dict[str, type[Model]] = {}

    @classmethod
    def register(
        cls,
        name: str | None = None,
    ) -> Callable[[type[Model]], type[Model]]:
        def decorator(model_cls: type[Model]) -> type[Model]:
            if not issubclass(model_cls, Model):
                raise TypeError(f"{model_cls.__name__} must subclass Model.")

            registry_name = cls._normalize_name(name or getattr(model_cls, "model_name", model_cls.__name__))
            cls._registry[registry_name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def _normalize_name(cls, name: str) -> str:
        return name.strip().lower().replace("-", "").replace("_", "")

    @classmethod
    def available_models(cls) -> list[str]:
        return sorted(cls._registry)

    @classmethod
    def get(cls, name: str) -> type[Model]:
        normalized_name = cls._normalize_name(name)
        if normalized_name not in cls._registry:
            available = ", ".join(cls.available_models()) or "none"
            raise KeyError(f"Unknown model '{name}'. Available models: {available}.")
        return cls._registry[normalized_name]

    @classmethod
    def build(cls, name: str, config: dict[str, Any] | None = None, **kwargs: Any) -> Model:
        model_cls = cls.get(name)
        model_config = dict(config or {})
        model_config.setdefault("name", name)

        instance = model_cls(model_config, **kwargs)
        if not isinstance(instance, Model):
            raise TypeError(f"Resolved model '{name}' did not return a Model instance.")
        return instance

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> Model:
        if not isinstance(config, dict):
            raise TypeError("Model config must be a dictionary.")

        model_config = config.get("model", config)
        name = config.get("name") or config.get("model_name") or model_config.get("name")
        if name is None:
            raise KeyError("Model config must define a 'name', 'model', or 'model_name'.")

        return cls.build(str(name), config=config)


ModelRegistry.register("molmoact2")(MolmoAct2)
ModelRegistry.register("recap_value_critic")(RECAPValueCritic)
ModelRegistry.register("dinov2_value_critic")(DINOv2ValueCritic)
ModelRegistry.register("vjepa2_value_critic")(VJEPA21ValueCritic)


__all__ = [
    "DINOv2ValueCritic",
    "Model",
    "ModelRegistry",
    "MolmoAct2",
    "RECAPValueCritic",
    "VJEPA21ValueCritic",
    "ValueCritic",
]