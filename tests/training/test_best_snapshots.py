import pytest

from open_badger.training.checkpointing import BestSnapshots, tracked_snapshots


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
