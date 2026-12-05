"""Model registry and shared abstractions for policy implementations.

The registry is intentionally narrow: it resolves a logical model identifier such as
"molmoact2" to a concrete implementation class, while the training/inference layers
remain responsible for backend-specific orchestration.
"""

from __future__ import annotations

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

    def training_step(self, batch: Any) -> dict[str, Any]:
        """Apply the default training-step workflow for a model-specific policy."""
        inputs = self.preprocess_batch(batch)
        outputs = self(inputs)
        loss = self.compute_loss(batch, outputs)
        return {"loss": loss, "outputs": outputs}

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


class RECAPValueCritic(Model):
    """Distributional time-to-completion critic used by RECAP-style training.

    The 201 output classes represent 0 through 199 steps remaining and a
    saturated final class for 200 or more steps.
    """

    model_name = "recap_value_critic"
    hidden_size = 2048
    num_value_bins = 201
    max_value_class = num_value_bins - 1

    def build_network(self) -> None:
        try:
            from transformers import AutoModelForVision2Seq
        except ImportError as exc:
            raise ImportError(
                "RECAPValueCritic requires transformers; install the project's model dependencies."
            ) from exc

        model_config = self.config.get("model", self.config) or {}
        checkpoint_config = model_config.get("checkpoint", {}) or {}
        if isinstance(checkpoint_config, Mapping):
            checkpoint = (
                checkpoint_config.get("repo_id")
                or checkpoint_config.get("path")
                or model_config.get("pretrained_model_name_or_path")
            )
            revision = checkpoint_config.get("revision")
        else:
            checkpoint = checkpoint_config
            revision = None
        if checkpoint is None:
            raise ValueError(
                "RECAPValueCritic requires `model.checkpoint.repo_id` (or "
                "`model.checkpoint.path`) for a compatible 2048-wide vision-language model."
            )

        load_kwargs: dict[str, Any] = {"torch_dtype": self.dtype}
        if revision is not None:
            load_kwargs["revision"] = revision
        pretrained_model = AutoModelForVision2Seq.from_pretrained(
            str(checkpoint),
            **load_kwargs,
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
        if hasattr(pretrained_model, "lm_head"):
            del pretrained_model.lm_head

        self.backbone = backbone
        self.value_head = nn.Linear(self.hidden_size, self.num_value_bins)
        self.value_softmax = nn.Softmax(dim=-1)
        self.return_key = str(model_config.get("return_key", "return"))
        self.to(device=self.device, dtype=self.dtype)

    @staticmethod
    def returns_to_classes(returns: Any, *, device: torch.device | None = None) -> torch.Tensor:
        """Map observed steps-to-completion to zero-based RECAP target classes."""
        values = torch.as_tensor(returns, dtype=torch.float32, device=device)
        if values.ndim > 2 or (values.ndim == 2 and values.shape[-1] != 1):
            raise ValueError(
                "RECAP return targets must contain one scalar per example, "
                f"got shape {tuple(values.shape)}."
            )
        if not bool(torch.isfinite(values).all()):
            raise ValueError("RECAP return targets must be finite.")
        return torch.floor(values.reshape(-1)).to(dtype=torch.long).clamp(
            min=0,
            max=RECAPValueCritic.max_value_class,
        )

    def preprocess_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Remove the return target and pass model-ready VLM inputs to the backbone."""
        if not isinstance(batch, Mapping):
            raise TypeError("RECAPValueCritic expects a mapping batch.")
        return {key: value for key, value in batch.items() if key != self.return_key}

    def forward(
        self,
        inputs: Mapping[str, Any],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Return value logits and their normalized distribution over completion bins."""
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

        logits = self.value_head(pooled)
        return {"logits": logits, "probabilities": self.value_softmax(logits)}

    def compute_loss(self, batch: Any, outputs: Any) -> torch.Tensor:
        """Apply cross-entropy to the observed time-to-completion class."""
        if not isinstance(batch, Mapping):
            raise TypeError("RECAPValueCritic loss batches must be mappings.")
        if self.return_key not in batch:
            raise KeyError(
                f"RECAPValueCritic training batches require the {self.return_key!r} target."
            )
        if not isinstance(outputs, Mapping) or not torch.is_tensor(outputs.get("logits")):
            raise TypeError("RECAPValueCritic outputs must contain a logits tensor.")
        logits = outputs["logits"]
        if logits.ndim != 2 or logits.shape[-1] != self.num_value_bins:
            raise ValueError(
                "RECAPValueCritic logits must have shape "
                f"[batch, {self.num_value_bins}], got {tuple(logits.shape)}."
            )
        targets = self.returns_to_classes(batch[self.return_key], device=logits.device)
        if targets.shape[0] != logits.shape[0]:
            raise ValueError(
                "RECAPValueCritic target count does not match the prediction batch size."
            )
        return nn.functional.cross_entropy(logits, targets)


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


__all__ = ["Model", "ModelRegistry", "MolmoAct2", "RECAPValueCritic"]