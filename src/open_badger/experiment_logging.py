"""Optional console, TensorBoard, and Weights & Biases training metrics."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml

# Set by launchers (local container, EC2, SageMaker, CHTC) to identify the job. They are
# recorded in the W&B config and used for the run id and tags; none are secrets.
RUN_ID_ENV = "OPEN_BADGER_RUN_ID"
ENVIRONMENT_VARIABLES = (
    "OPEN_BADGER_LAUNCHER",
    "OPEN_BADGER_INSTANCE_TYPE",
    "OPEN_BADGER_IMAGE_TAG",
    "OPEN_BADGER_GIT_SHA",
    "OPEN_BADGER_JOB_NAME",
)


class MetricLogger(Protocol):
    """Anything that accepts scalar metrics at an update and can be closed."""

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Record ``metrics`` at update ``step``."""

    def close(self) -> None:
        """Flush and release resources."""


class ExperimentLogger:
    """Fan out scalar training metrics to configured experiment backends."""

    def __init__(
        self,
        config: Mapping[str, Any],
        run_config: Mapping[str, Any],
        *,
        repository_root: Path,
        default_run_name: str,
    ) -> None:
        self.console = bool(config.get("console", True))
        tensorboard_config = config.get("tensorboard", {}) or {}
        wandb_config = config.get("wandb", {}) or {}
        self.writer = None
        self.wandb_run = None
        with ExitStack() as resources:
            if tensorboard_config.get("enabled", False):
                from torch.utils.tensorboard import SummaryWriter

                log_dir = Path(
                    tensorboard_config.get("log_dir")
                    or Path("outputs/tensorboard") / default_run_name
                ).expanduser()
                if not log_dir.is_absolute():
                    log_dir = repository_root / log_dir
                self.writer = SummaryWriter(log_dir=str(log_dir))
                resources.callback(self.writer.close)
                self.writer.add_text(
                    "run/config",
                    yaml.safe_dump(dict(run_config), sort_keys=True),
                )

            if wandb_config.get("enabled", False):
                self.wandb_run = _init_wandb(wandb_config, run_config, default_run_name)
                if self.wandb_run is not None:
                    resources.callback(self.wandb_run.finish)
            self._resources = resources.pop_all()

    def log_metrics(self, metrics: Mapping[str, float], *, step: int) -> None:
        """Print ``metrics`` and send them to TensorBoard and W&B when enabled."""
        if self.console:
            values = " ".join(f"{name}={value:.6g}" for name, value in metrics.items())
            print(f"update={step} {values}", flush=True)
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, global_step=step)
        if self.wandb_run is not None:
            self.wandb_run.log(dict(metrics), step=step)

    def close(self) -> None:
        """Close the TensorBoard writer and finish the W&B run."""
        self._resources.close()


def environment_info() -> dict[str, str]:
    """Launcher-provided job metadata (``OPEN_BADGER_*``), omitting unset variables."""
    return {
        name.removeprefix("OPEN_BADGER_").lower(): os.environ[name]
        for name in ENVIRONMENT_VARIABLES
        if os.environ.get(name)
    }


def _init_wandb(
    wandb_config: Mapping[str, Any],
    run_config: Mapping[str, Any],
    default_run_name: str,
) -> Any | None:
    """Start a W&B run, degrading to offline mode, then to no W&B, instead of crashing.

    Only explicitly configured values are passed on, so W&B's own environment variables
    (``WANDB_API_KEY``, ``WANDB_MODE``, ``WANDB_PROJECT``, ``WANDB_ENTITY``, ``WANDB_DIR``)
    apply otherwise. A stable run id (config ``run_id`` or ``OPEN_BADGER_RUN_ID``) makes a
    job restarted after preemption continue the same run.
    """
    import wandb

    environment = environment_info()
    kwargs: dict[str, Any] = {
        "project": wandb_config.get("project")
        or os.environ.get("WANDB_PROJECT")
        or "open-badger",
        "name": wandb_config.get("run_name") or default_run_name,
        "config": {**dict(run_config), **({"environment": environment} if environment else {})},
    }
    for key in ("entity", "mode", "group", "job_type"):
        if wandb_config.get(key):
            kwargs[key] = str(wandb_config[key])
    run_id = wandb_config.get("run_id") or os.environ.get(RUN_ID_ENV)
    if run_id:
        kwargs.update(id=str(run_id), resume="allow")
    tags = [str(tag) for tag in wandb_config.get("tags") or ()]
    if environment.get("launcher"):
        tags.append(f"launcher:{environment['launcher']}")
    if tags:
        kwargs["tags"] = tags

    try:
        return wandb.init(**kwargs)
    except Exception as error:  # noqa: BLE001 - a logging failure must not kill a paid job
        warnings.warn(
            f"W&B initialization failed ({error!r}); retrying in offline mode. "
            "Sync later with `wandb sync`.",
            stacklevel=3,
        )
    try:
        return wandb.init(**{**kwargs, "mode": "offline"})
    except Exception as error:  # noqa: BLE001
        warnings.warn(
            f"W&B offline mode also failed ({error!r}); continuing without W&B.",
            stacklevel=3,
        )
        return None


def default_run_name(model_name: str, dataset_id: str) -> str:
    """Create a timestamped, filesystem-safe run name."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe_model = _safe_name(model_name)
    safe_dataset = _safe_name(dataset_id)
    return f"{safe_model}-{safe_dataset}-{timestamp}"


def _safe_name(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in "-_." else "-" for character in value)
    return safe.strip("-.") or "run"
