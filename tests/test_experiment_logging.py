import sys
from types import ModuleType, SimpleNamespace

import pytest

from open_badger.experiment_logging import ExperimentLogger


def test_experiment_logger_fans_metrics_out_to_tensorboard_and_wandb(
    monkeypatch,
    tmp_path,
):
    writer_events = []

    class FakeWriter:
        def __init__(self, *, log_dir):
            writer_events.append(("init", log_dir))

        def add_text(self, tag, value):
            writer_events.append(("text", tag, value))

        def add_scalar(self, tag, value, *, global_step):
            writer_events.append(("scalar", tag, value, global_step))

        def close(self):
            writer_events.append(("close",))

    wandb_events = []
    fake_run = SimpleNamespace(
        log=lambda metrics, *, step: wandb_events.append(("log", metrics, step)),
        finish=lambda: wandb_events.append(("finish",)),
    )
    fake_wandb = ModuleType("wandb")
    fake_wandb.init = lambda **kwargs: (
        wandb_events.append(("init", kwargs)) or fake_run
    )
    monkeypatch.setitem(
        sys.modules,
        "torch.utils.tensorboard",
        SimpleNamespace(SummaryWriter=FakeWriter),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    logger = ExperimentLogger(
        {
            "console": False,
            "tensorboard": {"enabled": True, "log_dir": str(tmp_path / "tb")},
            "wandb": {"enabled": True, "project": "test-project"},
        },
        {"training": {"max_steps": 2}},
        repository_root=tmp_path,
        default_run_name="test-run",
    )

    logger.log_metrics({"train/loss": 0.5}, step=1)
    logger.close()

    assert ("init", str(tmp_path / "tb")) in writer_events
    assert ("scalar", "train/loss", 0.5, 1) in writer_events
    assert ("close",) in writer_events
    assert wandb_events[0][0] == "init"
    assert ("log", {"train/loss": 0.5}, 1) in wandb_events
    assert ("finish",) in wandb_events


def test_experiment_logger_uses_timestamped_run_name_for_tensorboard(
    monkeypatch,
    tmp_path,
):
    writer_events = []

    class FakeWriter:
        def __init__(self, *, log_dir):
            writer_events.append(log_dir)

        def add_text(self, *_args):
            pass

        def add_scalar(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "torch.utils.tensorboard",
        SimpleNamespace(SummaryWriter=FakeWriter),
    )
    logger = ExperimentLogger(
        {"console": False, "tensorboard": {"enabled": True}},
        {},
        repository_root=tmp_path,
        default_run_name="model-dataset-run",
    )
    logger.close()

    assert writer_events == [
        str(tmp_path / "outputs/tensorboard/model-dataset-run")
    ]


def install_fake_wandb(monkeypatch, *, fail_modes=()):
    """Install a fake wandb whose init raises for the given modes (None = unspecified)."""
    calls = []
    run = SimpleNamespace(log=lambda *a, **k: None, finish=lambda: calls.append("finish"))
    fake = ModuleType("wandb")

    def init(**kwargs):
        calls.append(kwargs)
        if kwargs.get("mode") in fail_modes:
            raise RuntimeError("boom")
        return run

    fake.init = init
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return calls


def make_wandb_logger(tmp_path, **wandb_config):
    return ExperimentLogger(
        {"console": False, "wandb": {"enabled": True, **wandb_config}},
        {"model": {"name": "m"}},
        repository_root=tmp_path,
        default_run_name="auto-name",
    )


def clear_wandb_env(monkeypatch):
    for name in ("WANDB_PROJECT", "WANDB_MODE", "OPEN_BADGER_RUN_ID", "OPEN_BADGER_LAUNCHER",
                 "OPEN_BADGER_INSTANCE_TYPE", "OPEN_BADGER_IMAGE_TAG", "OPEN_BADGER_GIT_SHA",
                 "OPEN_BADGER_JOB_NAME"):
        monkeypatch.delenv(name, raising=False)


def test_unset_wandb_values_defer_to_the_environment(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    calls = install_fake_wandb(monkeypatch)

    make_wandb_logger(tmp_path, project=None, mode=None, entity=None).close()

    kwargs = calls[0]
    # No explicit mode/entity/id, so WANDB_MODE / WANDB_ENTITY apply; project has a default.
    assert "mode" not in kwargs and "entity" not in kwargs and "id" not in kwargs
    assert kwargs["project"] == "open-badger" and kwargs["name"] == "auto-name"


def test_project_falls_back_to_wandb_project_env_and_explicit_config_wins(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    calls = install_fake_wandb(monkeypatch)

    make_wandb_logger(tmp_path).close()
    make_wandb_logger(tmp_path, project="explicit", mode="offline", group="g").close()

    assert calls[0]["project"] == "from-env"
    explicit = next(c for c in calls if isinstance(c, dict) and c["project"] == "explicit")
    assert explicit["mode"] == "offline" and explicit["group"] == "g"


def test_stable_run_id_resumes_the_same_run(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    monkeypatch.setenv("OPEN_BADGER_RUN_ID", "job-123")
    calls = install_fake_wandb(monkeypatch)

    make_wandb_logger(tmp_path).close()
    make_wandb_logger(tmp_path, run_id="explicit-id").close()

    runs = [c for c in calls if isinstance(c, dict)]
    assert (runs[0]["id"], runs[0]["resume"]) == ("job-123", "allow")
    assert runs[1]["id"] == "explicit-id"


def test_launcher_metadata_is_recorded_in_config_and_tags(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    monkeypatch.setenv("OPEN_BADGER_LAUNCHER", "sagemaker")
    monkeypatch.setenv("OPEN_BADGER_INSTANCE_TYPE", "ml.g6e.xlarge")
    monkeypatch.setenv("OPEN_BADGER_GIT_SHA", "abc123")
    calls = install_fake_wandb(monkeypatch)

    make_wandb_logger(tmp_path, tags=["critic"]).close()

    kwargs = calls[0]
    assert kwargs["config"]["environment"] == {
        "launcher": "sagemaker", "instance_type": "ml.g6e.xlarge", "git_sha": "abc123",
    }
    assert kwargs["tags"] == ["critic", "launcher:sagemaker"]
    assert kwargs["config"]["model"] == {"name": "m"}


def test_wandb_failure_falls_back_to_offline_mode(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    calls = install_fake_wandb(monkeypatch, fail_modes=(None, "online"))

    with pytest.warns(UserWarning, match="offline"):
        logger = make_wandb_logger(tmp_path)

    assert [c.get("mode") for c in calls] == [None, "offline"]
    assert logger.wandb_run is not None
    logger.close()
    assert "finish" in calls


def test_training_continues_without_wandb_when_offline_also_fails(monkeypatch, tmp_path):
    clear_wandb_env(monkeypatch)
    install_fake_wandb(monkeypatch, fail_modes=(None, "offline"))

    with pytest.warns(UserWarning, match="continuing without W&B"):
        logger = make_wandb_logger(tmp_path)

    assert logger.wandb_run is None
    logger.log_metrics({"train/loss": 1.0}, step=1)
    logger.close()
