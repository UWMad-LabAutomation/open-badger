import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from open_badger.training import sweep_runner, sweeps
from open_badger.training.sweeps import (
    allocate_equally,
    anchor_count,
    build_plan,
    labeled_length,
    largest_feasible_budget,
    nested_order,
    subset_size,
)

REPO = Path(__file__).resolve().parents[2]
TASKS = [
    "CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "OpenCabinet",
    "OpenDrawer", "OpenStandMixerHead", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter", "PickPlaceToasterToCounter",
    "SlideDishwasherRack", "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave",
    "TurnOnSinkFaucet",
]
CORE = ["CoffeeSetupMug", "OpenDrawer", "TurnOffStove"]


def make_repo(tmp_path: Path, per_task: int = 24) -> Path:
    """A repo root with the real configs and a fake outcomes file: per task train, valid and test."""
    root = tmp_path / "repo"
    shutil.copytree(REPO / "configs", root / "configs")
    meta = root / "datasets/robocasa-atomic-17/meta"
    meta.mkdir(parents=True)
    episodes, test, index = {}, [], 0
    for task_number, task in enumerate(TASKS):
        for n in range(per_task):
            split = "valid" if n < 4 else "train"
            success = (n + task_number) % 3 != 0
            length = 100 + 7 * n + 3 * task_number
            episodes[str(index)] = {
                "success": success,
                "first_success_frame": length - 10 if success else None,
                "length": length,
                "split": split,
                "task": task,
                "source": "human" if n % 5 == 4 else "rollout",
                "policy": "human" if n % 5 == 4 else "gr00tFMPretrainAll",
            }
            if split == "train" and n >= per_task - 3:
                test.append(index)
            index += 1
    (meta / "episode_outcomes.json").write_text(json.dumps({"episodes": episodes}))
    (meta / "critic_split.json").write_text(json.dumps({"test_episodes": test}))
    return root


def write_sweep(root: Path, **overrides) -> Path:
    config = yaml.safe_load((REPO / "configs/experiments/critic/scaling.yaml").read_text())
    config["sweeps"]["B"]["core_tasks"] = CORE
    config["pause_seconds"] = 0
    config.update(overrides)
    path = root / "sweep.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture
def plan(tmp_path):
    root = make_repo(tmp_path)
    return build_plan(write_sweep(root), root)


def test_nested_order_is_deterministic_nested_and_stratified():
    episodes = list(range(300))
    stratum = lambda e: (e % 3, e % 7 == 0)  # noqa: E731
    order = nested_order(episodes, stratum, seed=1)
    assert order == nested_order(list(reversed(episodes)), stratum, seed=1)
    assert order != nested_order(episodes, stratum, seed=2)
    assert sorted(order) == episodes
    pool = Counter(stratum(e) for e in episodes)
    for size in (20, 75, 150, 299):
        prefix = Counter(stratum(e) for e in order[:size])
        assert all(abs(prefix[k] - n * size / len(episodes)) < 1.5 for k, n in pool.items())


def test_subset_size_and_equal_allocation():
    assert [subset_size(f, 3923) for f in (0.0625, 0.125, 0.25, 0.5, 1.0)] == [245, 490, 981, 1962, 3923]
    assert allocate_equally(10, [5, 5, 5]) == [4, 3, 3]
    assert allocate_equally(10, [3, 5, 5]) is None
    assert largest_feasible_budget([230, 232, 233]) == 690
    assert largest_feasible_budget([5, 9]) == 10


def test_anchor_count_follows_the_labeled_length():
    success = {"success": True, "first_success_frame": 31, "length": 100}
    failure = {"success": False, "first_success_frame": None, "length": 100}
    assert labeled_length(success) == 32 and anchor_count(success, 16) == 2
    assert labeled_length(failure) == 100 and anchor_count(failure, 16) == 7


def test_dataset_size_sweep_is_nested_stratified_and_shares_validation(plan):
    experiments = [e for e in plan.experiments if e.sweep == "A"]
    trains = [set(e.train_episodes) for e in experiments]
    assert all(small < large for small, large in zip(trains, trains[1:]))
    assert len({tuple(e.validation_episodes) for e in experiments}) == 1
    assert all(len(e.tasks) == 17 for e in experiments[2:])
    assert [len(e.train_episodes) for e in experiments] == [
        subset_size(f, len(experiments[-1].train_episodes)) for f in (0.0625, 0.125, 0.25, 0.5, 1.0)
    ]
    assert all(e.max_stratum_deviation < 1.5 for e in experiments)
    assert [e.updates for e in experiments] == sorted(e.updates for e in experiments)


def test_splits_never_overlap_and_exclude_the_test_split(plan, tmp_path):
    root = tmp_path / "repo"
    test = set(json.loads((root / "datasets/robocasa-atomic-17/meta/critic_split.json").read_text())["test_episodes"])
    for e in plan.experiments:
        assert not (set(e.train_episodes) & set(e.validation_episodes))
        assert not ((set(e.train_episodes) | set(e.validation_episodes)) & test)


def human_episodes(root):
    episodes = json.loads((root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json").read_text())["episodes"]
    return {int(k) for k, r in episodes.items() if r["source"] == "human"}


def test_shipped_sweep_trains_on_human_demonstrations_too(plan, tmp_path):
    humans = human_episodes(tmp_path / "repo")
    assert humans
    assert all(set(e.train_episodes) & humans for e in plan.experiments if e.sweep == "A" and e.id != "A_6p25")


def test_source_filter_keeps_human_demonstrations_out_of_every_split(tmp_path):
    root = make_repo(tmp_path)
    jobs = root / "configs/experiments/critic"
    job = yaml.safe_load((jobs / "jepa_action_conditioned.yaml").read_text())
    job["data"]["overrides"]["source_filter"] = {"sources": ["rollout"], "policy_prefixes": ["gr00t"]}
    (jobs / "filtered.yaml").write_text(yaml.safe_dump(job))
    config = yaml.safe_load((REPO / "configs/experiments/critic/scaling.yaml").read_text())
    config.update(base_job="configs/experiments/critic/filtered.yaml", pause_seconds=0)
    config["sweeps"]["B"]["core_tasks"] = CORE
    path = root / "sweep.yaml"
    path.write_text(yaml.safe_dump(config))
    humans = human_episodes(root)
    for e in build_plan(path, root).experiments:
        assert not ((set(e.train_episodes) | set(e.validation_episodes)) & humans)


def test_task_diversity_sweep_fixes_episodes_and_the_core_validation_set(plan, tmp_path):
    experiments = [e for e in plan.experiments if e.sweep == "B"]
    assert [len(e.tasks) for e in experiments] == [3, 6, 9, 12, 17]
    assert len({len(e.train_episodes) for e in experiments}) == 1
    assert len({tuple(e.validation_episodes) for e in experiments}) == 1
    assert all(set(CORE) <= set(e.tasks) for e in experiments)
    # 24 episodes per task, 4 valid and 3 test leave 17 training episodes each (humans included): 3 core tasks give 51.
    assert len(experiments[0].train_episodes) == 51
    assert experiments[0].per_task_train_episodes == {t: 17 for t in sorted(CORE)}
    task_sets = [set(e.tasks) for e in experiments]
    assert all(a < b for a, b in zip(task_sets, task_sets[1:]))
    records = sweeps.load_episode_records(
        tmp_path / "repo/datasets/robocasa-atomic-17/meta/episode_outcomes.json"
    )
    core_training = [
        {ep for ep in e.train_episodes if records[ep]["task"] in CORE} for e in experiments
    ]
    assert all(a >= b for a, b in zip(core_training, core_training[1:]))
    assert {records[e]["task"] for e in experiments[0].validation_episodes} == set(CORE)


def test_an_infeasible_episode_budget_is_rejected(tmp_path):
    root = make_repo(tmp_path)
    config = yaml.safe_load((REPO / "configs/experiments/critic/scaling.yaml").read_text())
    config["sweeps"]["B"].update(core_tasks=CORE, episode_budget=52)
    config["pause_seconds"] = 0
    path = root / "sweep.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="infeasible"):
        build_plan(path, root)


def test_require_block_guards_the_shared_configuration(tmp_path):
    root = make_repo(tmp_path)
    config = yaml.safe_load((REPO / "configs/experiments/critic/scaling.yaml").read_text())
    config["sweeps"]["B"]["core_tasks"] = CORE
    config["require"]["value.failure_penalty"] = 600.0
    path = root / "sweep.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="require"):
        build_plan(path, root)


def test_generated_jobs_carry_the_scaled_schedule(plan):
    experiment = next(e for e in plan.experiments if e.id == "A_25")
    model, data = experiment.job["model"]["overrides"], experiment.job["data"]["overrides"]
    assert model["training"]["seed"] == 42
    assert model["finetuning"]["scheduler"]["warmup_steps"] == experiment.warmup_steps
    assert model["training"]["validation"]["every_steps"] == experiment.validation_every
    assert data["source"]["episodes"] == sorted(set(experiment.train_episodes) | set(experiment.validation_episodes))
    assert data["validation"]["episodes"] == experiment.validation_episodes
    assert experiment.support_width == 2100.0
    assert experiment.updates == -(-5 * experiment.batches_per_epoch // 2)
    assert experiment.batches_per_epoch == -(-experiment.train_anchors // 64)


def test_selection_by_sweep_and_by_id(plan):
    assert [e.id for e in plan.select(["B"])][0] == "B_t03"
    assert len(plan.select(["all"])) == 10
    assert [e.id for e in plan.select(None, ["A_50"])] == ["A_50"]
    with pytest.raises(KeyError):
        plan.select(None, ["nope"])


def fake_training(monkeypatch, fail=()):
    """Replace the training process with one that writes the files a real run would."""
    launched = []

    def command(plan, experiment, layout, status, wandb):
        launched.append(experiment.id)
        code = f"""
import json, sys
from pathlib import Path
ckpt = Path({str(layout.checkpoints)!r}) / "model" / "local" / "full_finetune"
print("Dataset: local @ None; 10 frames, {len(experiment.train_episodes)} episodes")
print("Training for {experiment.updates} updates ({experiment.batches_per_epoch} batches per epoch).")
print("Training samples: {experiment.train_anchors}.")
print("Validation every 5 updates on {experiment.validation_anchors} frames: all=1")
if {experiment.id!r} in {list(fail)!r}:
    sys.exit(3)
def snap(name, step, mae):
    d = ckpt / name; d.mkdir(parents=True)
    metrics = {{"val/expected_return_mae": mae, "val/expected_abs_bin_error": mae / 10, "val/loss_q": 3.0, "val/loss_pred": 0.4}}
    (d / "metadata.json").write_text(json.dumps({{"step": step, "metrics": metrics}}))
snap("best", {experiment.updates - 1}, 210.0)
snap("final", {experiment.updates}, 231.0)
"""
        return [sys.executable, "-c", code]

    monkeypatch.setattr(sweep_runner, "_command", command)
    return launched


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    monkeypatch.setattr(sweep_runner, "REPO_ROOT", root)
    return root, write_sweep(root)


def test_dry_run_prints_the_matrix_and_writes_nothing(repo, capsys, monkeypatch):
    root, config = repo
    launched = fake_training(monkeypatch)
    assert sweep_runner.main(["--config", str(config), "--dry-run"]) == 0
    output = capsys.readouterr().out
    for experiment_id in ("A_6p25", "A_100", "B_t03", "B_t17"):
        assert experiment_id in output
    assert "updates" in output and "anchors" in output and "TurnOffStove" in output
    assert not launched
    assert not (root / "outputs").exists()


def test_failures_do_not_stop_the_sweep_and_resume_skips_completed_experiments(repo, monkeypatch):
    root, config = repo
    launched = fake_training(monkeypatch, fail=["A_25"])
    assert sweep_runner.main(["--config", str(config), "--sweep", "A", "--no-wandb"]) == 1
    assert launched == ["A_6p25", "A_12p5", "A_25", "A_50", "A_100"]
    output = root / "outputs/critic_scaling"
    states = {r["id"]: r["state"] for r in json.loads((output / "results.json").read_text())["experiments"]}
    assert states["A_25"] == "failed" and states["A_100"] == "completed" and states["B_t03"] == "pending"
    assert (output / "A_25/train.log").is_file() and (output / "manifests/A_25.json").is_file()

    # Without --resume the unfinished experiment is not silently overwritten.
    launched.clear()
    assert sweep_runner.main(["--config", str(config), "--sweep", "A", "--no-wandb"]) == 2
    assert not launched

    launched = fake_training(monkeypatch)
    assert sweep_runner.main(["--config", str(config), "--sweep", "A", "--resume", "--no-wandb"]) == 0
    assert launched == ["A_25"]
    status = json.loads((output / "A_25/status.json").read_text())
    assert status["state"] == "completed" and status["attempts"] == 2


def test_single_experiment_run_and_consolidated_results(repo, monkeypatch):
    root, config = repo
    launched = fake_training(monkeypatch)
    assert sweep_runner.main(["--config", str(config), "--experiment", "B_t06", "--no-wandb"]) == 0
    assert launched == ["B_t06"]
    output = root / "outputs/critic_scaling"
    rows = json.loads((output / "results.json").read_text())["experiments"]
    assert len(rows) == 10
    row = next(r for r in rows if r["id"] == "B_t06")
    assert row["state"] == "completed" and row["plan_mismatches"] == []
    assert row["best_expected_return_mae"] == 210.0
    assert row["best_support_normalized_mae"] == pytest.approx(210.0 / 2100)
    assert row["final_support_normalized_mae"] == pytest.approx(231.0 / 2100)
    assert row["final_expected_bucket_error"] == pytest.approx(23.1)
    assert row["final_loss_q"] == 3.0 and row["final_loss_pred"] == 0.4
    assert row["optimizer_updates"] == row["planned_updates"]
    assert row["train_episodes"] == 51 and row["train_anchors"] > 0 and row["validation_anchors"] > 0
    with (output / "results.csv").open() as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 10 and {r["id"] for r in table} >= {"A_6p25", "B_t17"}
    pending = next(r for r in table if r["id"] == "A_100")
    assert pending["state"] == "pending" and pending["final_expected_return_mae"] == ""
    job = yaml.safe_load((output / "B_t06/job.yaml").read_text())
    assert job["model"]["overrides"]["training"]["seed"] == 42
    assert (output / "B_t06/train.log").is_file()


def test_force_moves_earlier_state_aside(repo, monkeypatch):
    root, config = repo
    launched = fake_training(monkeypatch)
    args = ["--config", str(config), "--experiment", "A_12p5", "--no-wandb"]
    assert sweep_runner.main(args) == 0
    assert sweep_runner.main(args) == 0 and launched == ["A_12p5"]  # completed: skipped
    assert sweep_runner.main([*args, "--force"]) == 0 and launched == ["A_12p5", "A_12p5"]
    assert list((root / "outputs/critic_scaling/_superseded").iterdir())


def test_shipped_sweep_config_matches_the_requested_setup():
    config = yaml.safe_load((REPO / "configs/experiments/critic/scaling.yaml").read_text())
    fractions = [e["fraction"] for e in config["sweeps"]["A"]["experiments"]]
    counts = [e["num_tasks"] for e in config["sweeps"]["B"]["experiments"]]
    assert fractions == [0.0625, 0.125, 0.25, 0.5, 1.0] and counts == [3, 6, 9, 12, 17]
    assert len(config["sweeps"]["B"]["core_tasks"]) == 3
    assert config["base_job"] == "configs/experiments/critic/jepa_action_conditioned.yaml"
    assert config["require"]["value.failure_penalty"] == 1050.0
    assert config["require"]["data.loader.batch_size"] == 64
    assert config["require"]["training.gradient_accumulation_steps"] == 2
