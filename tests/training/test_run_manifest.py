import json

import torch

from open_badger.training.manifest import (
    code_revision,
    episode_composition,
    run_manifest,
    write_run_manifest,
)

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
