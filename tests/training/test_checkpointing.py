import json

import pytest
import torch

from open_badger.training.checkpointing import (
    BestSnapshots,
    TrainingCheckpointManager,
    code_revision,
    episode_composition,
    run_manifest,
    tracked_snapshots,
    write_run_manifest,
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)


def test_checkpoint_round_trips_model_optimizer_and_latest_pointer(tmp_path):
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = model.layer(torch.ones(1, 2)).square().mean()
    loss.backward()
    optimizer.step()
    expected_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    manager = TrainingCheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=2,
        identity={"model": "tiny", "strategy": "full_finetune"},
    )

    path = manager.save(model, optimizer, step=1)

    restored_model = TinyModel()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.01)
    step = manager.load("latest", restored_model, restored_optimizer)

    assert path.name == "checkpoint-00000001"
    assert (path / "model.safetensors").is_file()
    assert (path / "training_state.pt").is_file()
    assert step == 1
    assert all(
        torch.equal(value, restored_model.state_dict()[name])
        for name, value in expected_state.items()
    )
    assert restored_optimizer.state_dict()["state"]


def test_checkpoint_retention_keeps_only_newest_checkpoints(tmp_path):
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    manager = TrainingCheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=2,
        identity={"model": "tiny"},
    )

    for step in range(1, 4):
        manager.save(model, optimizer, step=step)

    assert sorted(path.name for path in manager.directory.glob("checkpoint-*")) == [
        "checkpoint-00000002",
        "checkpoint-00000003",
    ]
    assert manager.load("latest", model, optimizer) == 3


def test_checkpoint_rejects_identity_mismatch(tmp_path):
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    manager = TrainingCheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=1,
        identity={"strategy": "lora"},
    )
    manager.save(model, optimizer, step=1)
    other_run = TrainingCheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=1,
        identity={"strategy": "full_finetune"},
    )
    other_model = TinyModel()

    with pytest.raises(ValueError, match="does not match"):
        other_run.load("latest", other_model, torch.optim.AdamW(other_model.parameters()))


def test_resume_auto_starts_fresh_until_a_checkpoint_exists(tmp_path):
    from open_badger.training.checkpointing import resolve_resume

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    manager = TrainingCheckpointManager(tmp_path / "ckpt", keep_last_n=1, identity={})

    assert resolve_resume("auto", manager) is None
    assert resolve_resume(None, manager) is None
    assert resolve_resume("latest", manager) == "latest"
    manager.save(model, optimizer, step=1)
    assert resolve_resume("auto", manager) == "latest"


def test_retention_keeps_the_highest_steps_even_when_modification_times_disagree(tmp_path):
    import os

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    roomy = TrainingCheckpointManager(tmp_path / "ckpt", keep_last_n=3, identity={})
    for step in (1, 2, 3):
        roomy.save(model, optimizer, step=step)
    # Simulate a restore from S3: the newest step ends up with the oldest timestamp.
    for step, age in ((1, 0), (2, 100), (3, 200)):
        path = roomy.directory / f"checkpoint-{step:08d}"
        os.utime(path, (1_000_000 - age, 1_000_000 - age))

    manager = TrainingCheckpointManager(tmp_path / "ckpt", keep_last_n=2, identity={})
    manager.save(model, optimizer, step=4)

    assert sorted(p.name for p in manager.directory.glob("checkpoint-*")) == [
        "checkpoint-00000003",
        "checkpoint-00000004",
    ]


class FakeManager:
    def __init__(self, existing=None):
        self.saved, self.existing = [], existing or {}

    def snapshot_metrics(self, name):
        return self.existing.get(name, {})

    def save_snapshot(self, name, model, *, step, metrics):
        self.saved.append((name, step, dict(metrics)))


def test_tracked_snapshots_name_best_metric_and_extras():
    assert tracked_snapshots({"best_metric": "val/m"}) == {"best": "val/m"}
    assert tracked_snapshots({"best_metric": "val/m", "extra_best_metrics": {"best_post": "val_autonomous/post"}}) == {
        "best": "val/m", "best_post": "val_autonomous/post"}
    assert tracked_snapshots({}) == {}
    for bad in ({"best_metric": "m", "extra_best_metrics": {"best": "x"}}, {"extra_best_metrics": {"final": "x"}}):
        with pytest.raises(ValueError, match="cannot reuse"):
            tracked_snapshots(bad)


def test_each_snapshot_follows_its_own_metric():
    manager = FakeManager()
    tracker = BestSnapshots(manager, object(), {"best": "val/mae", "best_post": "val_autonomous/post"})
    tracker.update(100, {"val/mae": 5.0, "val_autonomous/post": 9.0})
    tracker.update(200, {"val/mae": 4.0, "val_autonomous/post": 9.5})
    tracker.update(300, {"val/mae": 4.5, "val_autonomous/post": 8.0})
    assert [(n, s) for n, s, _ in manager.saved] == [("best", 100), ("best_post", 100), ("best", 200), ("best_post", 300)]
    assert manager.saved[-1][2]["val/mae"] == 4.5 and tracker.last_validation["val_autonomous/post"] == 8.0


def test_resume_keeps_an_existing_snapshot_unless_beaten_and_missing_metrics_raise():
    manager = FakeManager({"best": {"val/mae": 3.0}})
    tracker = BestSnapshots(manager, object(), {"best": "val/mae"})
    tracker.update(10, {"val/mae": 3.5})
    assert manager.saved == []
    with pytest.raises(KeyError, match="not a validation metric"):
        tracker.update(20, {"val/other": 1.0})


RECORDS = {
    0: {"task": "A", "source": "human", "success": True},
    1: {"task": "A", "source": "rollout", "success": False},
    2: {"task": "A", "source": "rollout", "success": True},
    3: {"task": "B", "source": "rollout", "success": False},
}


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 3)
        self.head = torch.nn.Linear(3, 1)
        self.head.weight.requires_grad_(False)
        self.register_buffer("state_q01", torch.tensor([-1.0, -2.0]))
        self.register_buffer("state_q99", torch.tensor([1.0, 2.0]))
        self.register_buffer("other", torch.zeros(1))


def test_composition_counts_episodes_by_task_source_and_outcome():
    out = episode_composition(RECORDS, [0, 1, 2, 3])
    assert out["episodes"] == 4
    assert out["by_task"] == {"A": {"human/success": 1, "rollout/failure": 1, "rollout/success": 1}, "B": {"rollout/failure": 1}}


def test_code_revision_reports_every_field_even_without_a_repository(tmp_path):
    revision = code_revision(tmp_path)
    assert set(revision) == {"commit", "launcher_git_sha", "dirty", "tracked_diff_sha256", "changed_paths"}


def test_manifest_records_config_composition_parameters_and_normalization(tmp_path):
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"episodes": {str(k): v for k, v in RECORDS.items()}}), encoding="utf-8")
    data_config = {"source": {"root": str(tmp_path), "outcomes_path": str(outcomes), "episodes": [0, 1]},
                   "validation": {"resolved_episodes": {"A/rollout/success": [2], "B/rollout/failure": [3]}}}
    model_config = {"input": {"task_names": ["A", "B"]}, "training": {"seed": 42}}
    path = write_run_manifest(tmp_path / "run", model_config, data_config, Tiny(), [1, 2, 3], {"g": [1]}, max_updates=10, repository_root=tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["model_config"] == model_config and manifest["data_config"] == data_config and manifest["max_updates"] == 10
    assert manifest["parameters"]["total"] == 9 + 4 and manifest["parameters"]["trainable"] == 9 + 1
    assert manifest["parameters"]["by_module"] == {"encoder": 9, "head": 4}
    assert manifest["normalization"] == {"state_q01": [-1.0, -2.0], "state_q99": [1.0, 2.0]}
    assert manifest["dataset"]["train"]["episode_ids"] == [0, 1] and manifest["dataset"]["train"]["episodes"] == 2
    assert manifest["dataset"]["validation"]["A/rollout/success"]["episodes"] == 1
    assert manifest["anchors"] == {"train": 3, "validation": {"g": 1}} and manifest["supervision_weighting"] is None
    assert run_manifest(model_config, data_config, Tiny(), [1], None, max_updates=1, repository_root=tmp_path)["anchors"]["validation"] == {}
