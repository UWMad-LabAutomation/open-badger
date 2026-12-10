"""Model base class and the registry that maps model names to implementations."""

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
        """Registered name of the model."""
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
        """Load the weights of a training checkpoint artifact (``model.safetensors``) strictly."""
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
        """Move the model to ``device`` and remember it."""
        self.device = self._resolve_device(device)
        self.to(self.device)

    def set_dtype(self, dtype: str | torch.dtype) -> None:
        """Cast the model to ``dtype`` and remember it."""
        self.dtype = self._resolve_dtype(dtype)
        self.to(dtype=self.dtype)

    def load_checkpoint(self, path: str | None = None) -> None:
        """Load a state dict from ``path`` (or the configured checkpoint path); does nothing without one."""
        checkpoint_path = path or self.checkpoint_path
        if checkpoint_path is None:
            return

        state_dict = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        self.load_state_dict(state_dict, strict=False)

    def save_checkpoint(self, path: str | None = None) -> None:
        """Save the state dict to ``path`` (or the configured checkpoint path)."""
        checkpoint_path = path or self.checkpoint_path
        if checkpoint_path is None:
            raise ValueError("A checkpoint path must be provided to save a model state.")

        torch.save({"model_state_dict": self.state_dict()}, checkpoint_path)

    def freeze_parameters(self, freeze: bool = True, exclude: set[str] | None = None) -> None:
        """Set ``requires_grad`` to ``not freeze`` on every parameter except those named in ``exclude``."""
        exclude = exclude or set()
        for name, parameter in self.named_parameters():
            if name in exclude:
                continue
            parameter.requires_grad = not freeze

    def unfreeze_parameters(self, exclude: set[str] | None = None) -> None:
        """Make every parameter trainable except those named in ``exclude``."""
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


class ModelRegistry:
    """Factory and registry for concrete model implementations."""

    _registry: dict[str, type[Model]] = {}

    @classmethod
    def register(
        cls,
        name: str | None = None,
        *,
        aliases: tuple[str, ...] = (),
    ) -> Callable[[type[Model]], type[Model]]:
        """Class decorator registering a model under ``name`` (default: its ``model_name``).

        ``aliases`` are former names kept so configs and checkpoints written under them still load.
        """

        def decorator(model_cls: type[Model]) -> type[Model]:
            if not issubclass(model_cls, Model):
                raise TypeError(f"{model_cls.__name__} must subclass Model.")
            primary = name or getattr(model_cls, "model_name", model_cls.__name__)
            for registry_name in (primary, *aliases):
                cls._registry[cls._normalize_name(registry_name)] = model_cls
            return model_cls

        return decorator

    @classmethod
    def _normalize_name(cls, name: str) -> str:
        return name.strip().lower().replace("-", "").replace("_", "")

    @classmethod
    def available_models(cls) -> list[str]:
        """Sorted normalized names and aliases of every registered model."""
        return sorted(cls._registry)

    @classmethod
    def get(cls, name: str) -> type[Model]:
        """Model class registered under ``name`` or one of its aliases; raises ``KeyError`` for an unknown name."""
        normalized_name = cls._normalize_name(name)
        if normalized_name not in cls._registry:
            available = ", ".join(cls.available_models()) or "none"
            raise KeyError(f"Unknown model '{name}'. Available models: {available}.")
        return cls._registry[normalized_name]

    @classmethod
    def build(cls, name: str, config: dict[str, Any] | None = None, **kwargs: Any) -> Model:
        """Instantiate the model registered under ``name`` with ``config``."""
        model_cls = cls.get(name)
        model_config = dict(config or {})
        model_config.setdefault("name", name)

        instance = model_cls(model_config, **kwargs)
        if not isinstance(instance, Model):
            raise TypeError(f"Resolved model '{name}' did not return a Model instance.")
        return instance

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> Model:
        """Instantiate the model named by ``config['model']['name']``."""
        if not isinstance(config, dict):
            raise TypeError("Model config must be a dictionary.")

        model_config = config.get("model", config)
        name = config.get("name") or config.get("model_name") or model_config.get("name")
        if name is None:
            raise KeyError("Model config must define a 'name', 'model', or 'model_name'.")

        return cls.build(str(name), config=config)
