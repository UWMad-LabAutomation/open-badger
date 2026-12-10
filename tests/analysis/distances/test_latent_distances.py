import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from open_badger.analysis.distances import run as script
from open_badger.analysis.distances.metrics import (
    MetricConfig,
    episode_divergence,
    observation_metrics,
    sustained_run_start,
    timestep_metrics,
)
from open_badger.analysis.distances.store import float64_corner_error, pairwise_mean_l1
from open_badger.data.latents import LatentCache, clip_end_frames

REPO = Path(__file__).resolve().parents[3]
SMALL = MetricConfig(
    neighbor_counts=(2, 4), conditioned_counts=(2, 3), headline_k=2, separation_k=2, min_per_class=2
)


def line_distances(positions):
    positions = np.asarray(positions, dtype=float)
    d = np.abs(positions[:, None] - positions[None, :])
    np.fill_diagonal(d, np.nan)
    return d


def test_pairwise_methods_are_exact_symmetric_and_exclude_self():
    torch.manual_seed(0)
    x = torch.randn(7, 1000)
    reference = (x[:, None, :].double() - x[None, :, :].double()).abs().mean(-1).numpy()
    for method in ("cdist", "tiled"):
        d = pairwise_mean_l1(x, method=method, row_chunk=3, col_chunk=2, feature_chunk=300)
        assert torch.isnan(torch.diagonal(d)).all()
        assert torch.equal(d, d.T) or torch.allclose(d, d.T, equal_nan=True)
        off = ~np.eye(7, dtype=bool)
        assert np.abs(d.numpy() - reference)[off].max() < 1e-5
        assert float64_corner_error(x, d) < 1e-5


def test_bfloat16_inputs_are_accumulated_in_float32():
    x = torch.randn(4, 64).to(torch.bfloat16)
    d = pairwise_mean_l1(x, method="tiled")
    assert d.dtype == torch.float32
    exact = (x[0].double() - x[1].double()).abs().mean().item()
    assert d[0, 1].item() == pytest.approx(exact, rel=1e-5)


def test_observation_metrics_on_a_line_of_known_distances():
    success = np.array([True, True, True, False, False, False])
    out = observation_metrics(line_distances([0, 1, 2, 10, 11, 12]), success, SMALL)
    assert out["nn1_success"].tolist() == [1, 1, 1, 0, 0, 0]
    assert out["frac_success_k2"][0] == 1.0 and out["entropy_k2"][0] == 0.0
    assert out["frac_success_k4"][0] == 0.5 and out["entropy_k4"][0] == 1.0
    assert out["agreement_k4"][0] == 0.5
    assert out["d_nearest_success"][0] == 1 and out["d_nearest_failure"][0] == 10
    assert out["mean_d_success_k2"][0] == 1.5 and out["mean_d_failure_k2"][0] == 10.5
    assert out["d_nearest_same"][0] == 1 and out["d_nearest_opposite"][0] == 10
    assert out["d_nearest_same"][3] == 1 and out["d_nearest_opposite"][3] == 8
    assert out["sep_k2"][0] == pytest.approx((10.5 - 1.5) / 12.0)
    assert out["sep_k2"][5] < 0 < out["sep_k2"][0]
    assert out["ratio_success_to_failure_k2"][0] == pytest.approx(1.5 / 10.5)
    # Only two successes remain besides a successful query: three are unavailable, not substituted.
    assert np.isnan(out["mean_d_success_k3"][:3]).all() and np.isnan(out["sep_k3"][:3]).all()
    assert np.isnan(out["mean_d_failure_k3"][3:]).all()
    assert out["n_success_others"].tolist() == [2, 2, 2, 3, 3, 3]


def test_neighbor_counts_larger_than_the_population_are_nan():
    out = observation_metrics(line_distances([0, 1, 5]), np.array([True, True, False]), SMALL)
    assert np.isnan(out["frac_success_k4"]).all() and np.isnan(out["entropy_k4"]).all()
    assert not np.isnan(out["frac_success_k2"]).any()


def test_separated_clusters_give_perfect_discrimination_and_prior_aware_agreement():
    success = np.array([True] * 6 + [False] * 6)
    positions = np.r_[np.arange(6), 50 + np.arange(6)]
    d = line_distances(positions)
    obs = observation_metrics(d, success, SMALL)
    row = timestep_metrics(d, success, obs, SMALL)
    assert row["suitable"] == 1.0
    assert row["knn_auroc_k2"] == 1.0 and row["separation_auroc_k2"] == 1.0
    assert row["balanced_accuracy_k2"] == 1.0 and row["balanced_accuracy_prior_corrected_k2"] == 1.0
    assert row["recall_success_k2"] == 1.0 and row["recall_failure_k2"] == 1.0
    assert row["n_pairs_success_failure"] == 36 and row["n_pairs_total"] == 66
    assert row["dist_success_failure_median"] > row["dist_success_success_median"]
    assert row["between_within_ratio"] > 5
    assert row["agreement_lift_k2_success_queries"] == pytest.approx(1 - 5 / 11)


def test_indistinguishable_outcomes_score_near_chance_and_an_imbalance_does_not_inflate_it():
    rng = np.random.default_rng(0)
    success = np.r_[np.ones(60, dtype=bool), np.zeros(10, dtype=bool)]
    d = line_distances(rng.normal(size=70))
    obs = observation_metrics(d, success, MetricConfig())
    row = timestep_metrics(d, success, obs, MetricConfig())
    assert abs(row["knn_auroc_k10"] - 0.5) < 0.2
    assert abs(row["balanced_accuracy_prior_corrected_k10"] - 0.5) < 0.2
    # Majority vote on a 6:1 imbalance mostly says "success", so recall of failures is poor.
    assert row["recall_failure_k10"] < row["recall_success_k10"]
    # The raw agreement of success queries looks high only because successes are the prior.
    assert row["agreement_k10_success_queries"] > 0.7
    assert row["agreement_lift_k10_success_queries"] < row["agreement_k10_success_queries"] - 0.7


def test_timesteps_with_one_outcome_left_are_unsuitable_not_perfectly_separable():
    success = np.array([True] * 8 + [False])
    d = line_distances(np.arange(9))
    obs = observation_metrics(d, success, MetricConfig(min_per_class=2, neighbor_counts=(2,), conditioned_counts=(2,),
                                                        headline_k=2, separation_k=2))
    row = timestep_metrics(d, success, obs, MetricConfig(min_per_class=2, neighbor_counts=(2,), conditioned_counts=(2,),
                                                          headline_k=2, separation_k=2))
    assert row["suitable"] == 0.0 and row["n_failure"] == 1
    assert math.isnan(row["knn_auroc_k2"]) and math.isnan(row["balanced_accuracy_k2"])
    only_success = np.ones(5, dtype=bool)
    d = line_distances(np.arange(5))
    obs = observation_metrics(d, only_success, SMALL)
    assert timestep_metrics(d, only_success, obs, SMALL)["suitable"] == 0.0


def test_sustained_runs_ignore_isolated_spikes_and_nan():
    assert sustained_run_start(np.array([0, 1, 0, 1, 1, 1, 0], dtype=bool), 3) == 3
    assert sustained_run_start(np.array([1, 0, 1, 0, 1], dtype=bool), 2) is None


def test_divergence_recovery_and_time_to_end():
    config = MetricConfig(divergence_threshold=0.05, sustained_steps=3, initial_steps=2)
    frames = np.arange(10) * 16
    sep = np.array([0.3, 0.2, 0.1, -0.2, -0.3, -0.1, 0.2, 0.3, 0.4, 0.5])
    row = episode_divergence(frames, sep, np.zeros(10), 160, config)
    assert row["diverged"] and row["divergence_frame"] == 48
    assert row["frames_to_end_from_divergence"] == 160 - 1 - 48
    assert row["recovered"] and row["recovery_frame"] == 96 and row["num_recoveries"] == 1
    assert row["initial_success_like_fraction"] == 1.0

    spiky = np.array([0.3, -0.2, 0.3, -0.2, 0.3, -0.2, 0.3, 0.3, 0.3, 0.3])
    assert not episode_divergence(frames, spiky, np.zeros(10), 160, config)["diverged"]
    gap = sep.copy()
    gap[4] = np.nan
    assert not episode_divergence(frames, gap, np.zeros(10), 160, config)["diverged"]
    nn = episode_divergence(frames, sep, np.r_[np.zeros(5), np.ones(5)], 160, config)
    assert nn["nn_divergence_frame"] == 80


# ---- end to end on a fake cache -------------------------------------------------------------

TASKS = ["CoffeeSetupMug", "OpenDrawer"]


def fake_repo(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    shutil.copytree(REPO / "configs", root / "configs")
    dataset = root / "datasets/robocasa-atomic-17"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text(json.dumps({"fps": 20}))
    rng = np.random.default_rng(0)
    episodes, test, index = {}, [], 0
    cache_dir = root / "datasets/robocasa-atomic-17-vjepa256"
    LatentCache.write_meta(
        cache_dir,
        {
            "camera_keys": ["observation.images.robot0_agentview_left", "observation.images.robot0_agentview_right",
                            "observation.images.robot0_eye_in_hand"],
            "history_steps": 4, "history_stride": 4, "anchor_stride": 16, "horizon": 16,
            "tokens_per_camera": 2, "embed_dim": 4,
        },
    )
    cache = LatentCache(cache_dir)
    for task_number, task in enumerate(TASKS):
        for n in range(14):
            split = "valid" if n == 13 else "train"
            if n == 12:
                test.append(index)
            success = n % 2 == 0
            length = 70 + 5 * n if not success else 40 + 3 * n
            first = length - 3 if success else None
            episodes[str(index)] = {"success": success, "first_success_frame": first, "length": length + (3 if success else 0),
                                    "split": split, "task": task,
                                    "source": "rollout", "policy": "gr00tFMPretrainAll"}
            labeled = first + 1 if success else length
            frames = clip_end_frames(labeled, 16, 16)
            center = np.where(success, 0.0, 1.0)
            latents = torch.tensor(center + 0.05 * rng.normal(size=(len(frames), 3, 2, 4)), dtype=torch.bfloat16)
            cache.write_episode(index, latents)
            index += 1
    (dataset / "meta/episode_outcomes.json").write_text(json.dumps({"episodes": episodes}))
    (dataset / "meta/critic_split.json").write_text(json.dumps({"test_episodes": test}))
    config = yaml.safe_load((REPO / "configs/analysis/latent_distances.yaml").read_text())
    config["output_root"] = "outputs/latent_analysis"
    config["distance"].update(device="cpu", method="tiled", io_threads=2, feature_chunk=8)
    config["metrics"].update(neighbor_counts=[2, 4], conditioned_counts=[2, 3], headline_k=2, separation_k=2, min_per_class=3)
    config["task_sets"]["two"] = TASKS
    config["observations"]["min_frame"] = 16
    config["wandb"]["enabled"] = False
    path = root / "analysis.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(script, "REPO_ROOT", root)
    return root, path


def run(path, *extra):
    return script.main(["--config", str(path), "--task-set", "two", *extra])


def test_distances_are_saved_per_task_and_frame_and_resume_without_recomputing(tmp_path, monkeypatch, capsys):
    root, config = fake_repo(tmp_path, monkeypatch)
    calls = []
    original = script.pairwise_mean_l1
    monkeypatch.setattr(script, "pairwise_mean_l1", lambda x, **kw: calls.append(len(x)) or original(x, **kw))
    assert run(config, "--stage", "distances") == 0
    store = root / "outputs/latent_analysis/distances"
    files = sorted(store.glob("*/t*.npz"))
    assert files and len(calls) == len(files)
    saved = np.load(files[0])
    assert set(saved.files) >= {"distances", "episodes", "success", "task", "task_id", "timestep", "num_elements"}
    d = saved["distances"]
    assert d.shape == (len(saved["episodes"]),) * 2 and np.isnan(np.diag(d)).all()
    assert int(saved["num_elements"]) == 24
    test_episodes = set(json.loads((root / "datasets/robocasa-atomic-17/meta/critic_split.json").read_text())["test_episodes"])
    valid = {int(k) for k, v in json.loads((root / "datasets/robocasa-atomic-17/meta/episode_outcomes.json").read_text())["episodes"].items() if v["split"] == "valid"}
    used = {int(e) for f in files for e in np.load(f)["episodes"]}
    assert not used & (test_episodes | valid)

    calls.clear()
    assert run(config, "--stage", "distances") == 0
    assert calls == []
    files[3].unlink()
    assert run(config, "--stage", "distances") == 0
    assert len(calls) == 1


def test_metrics_stage_recomputes_everything_from_saved_distances(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    assert run(config, "--stage", "distances") == 0
    monkeypatch.setattr(script, "run_distances", lambda *a, **k: pytest.fail("distances must not be recomputed"))
    monkeypatch.setattr(script, "load_stack", lambda *a, **k: pytest.fail("latents must not be read"))
    assert run(config, "--stage", "metrics", "--no-plots", "--no-wandb") == 0
    out = root / "outputs/latent_analysis"
    for task in TASKS:
        for name in ("observations.csv", "timesteps.csv", "episodes.csv", "summary.json"):
            assert (out / "metrics" / task / name).is_file()
    timesteps = pd.read_csv(out / "metrics" / TASKS[0] / "timesteps.csv")
    suitable = timesteps[timesteps["suitable"] == 1.0]
    assert len(suitable) and (suitable["separation_auroc_k2"] > 0.95).all()
    late = timesteps[timesteps["n_failure"] < 3]
    assert len(late) and late["knn_auroc_k2"].isna().all()
    observations = pd.read_csv(out / "metrics" / TASKS[0] / "observations.csv")
    assert {"episode", "timestep", "success", "frac_success_k2", "entropy_k2", "sep_k2", "task_id"} <= set(observations.columns)
    assert len(observations) == timesteps["n_active"].sum()
    episodes = pd.read_csv(out / "metrics" / TASKS[0] / "episodes.csv")
    assert {"diverged", "divergence_frame", "recovered", "frames_to_end_from_divergence"} <= set(episodes.columns)
    run_dir = out / "runs/two"
    assert {"tasks.csv", "macro_timesteps.csv", "timesteps_all.csv", "episodes_all.csv", "summary.json"} <= {p.name for p in run_dir.iterdir()}
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary["per_task"]) == set(TASKS) and "macro_over_tasks" in summary


def test_benchmark_reports_methods_exactness_and_storage(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    assert run(config, "--stage", "benchmark", "--timestep", "0") == 0
    report = json.loads((root / "outputs/latent_analysis/benchmark.json").read_text())
    assert set(report["methods"]) == {"cdist", "tiled"}
    assert report["methods"]["tiled"]["max_relative_error_vs_float64"] < 1e-5
    assert report["episodes"] == 12 and report["fastest_accurate_method"] in report["methods"]
    assert report["estimates"]["selected"]["distance_matrix_bytes"] > 0
    assert report["estimates"]["two"]["observations"] == report["estimates"]["selected"]["observations"]


def test_a_method_that_fails_the_float64_check_stops_the_run(tmp_path, monkeypatch):
    root, config = fake_repo(tmp_path, monkeypatch)
    original = script.pairwise_mean_l1
    monkeypatch.setattr(script, "pairwise_mean_l1", lambda x, **kw: original(x, **kw) * 1.01)
    with pytest.raises(RuntimeError, match="float64"):
        run(config, "--stage", "distances")


def test_plots_and_comparisons_are_written(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    root, config = fake_repo(tmp_path, monkeypatch)
    assert run(config, "--stage", "distances") == 0
    from open_badger.analysis.distances import comparisons

    class Frames:
        def __init__(self, *_):
            pass

        def __call__(self, episode, frame):
            rng = np.random.default_rng(episode * 1000 + frame)
            return [rng.integers(0, 255, (16, 16, 3), dtype=np.uint8) for _ in range(3)]

    monkeypatch.setattr(comparisons, "DatasetFrames", Frames)
    monkeypatch.setattr(script.Setup, "data_config_for_frames", lambda self: {})
    assert run(config, "--stage", "metrics", "--no-wandb") == 0
    out = root / "outputs/latent_analysis"
    names = {p.name for p in (out / "plots" / TASKS[0]).iterdir()}
    assert {f"{n}.png" for n in ("01_distance_heatmaps", "02_distance_distributions", "03_neighbor_success_fraction",
                                 "04_neighbor_entropy", "05_separability", "06_population", "07_signed_separation",
                                 "08_episode_traces", "09_divergence", "10_same_vs_opposite")} <= names
    assert (out / "runs/two/macro_separability.png").is_file()
    comparison_names = {p.name for p in (out / "comparisons" / TASKS[0]).iterdir()}
    assert {"nearly_identical_opposite_outcomes.png", "failures_strongly_separated.png", "selected.json"} <= comparison_names
    selected = json.loads((out / "comparisons" / TASKS[0] / "selected.json").read_text())
    assert selected["nearly_identical_opposite_outcomes"][0]["relative_distance"] > 0


def test_shipped_config_selects_the_original_six_tasks():
    config = yaml.safe_load((REPO / "configs/analysis/latent_distances.yaml").read_text())
    assert config["task_sets"]["six"] == [
        "CoffeeSetupMug", "OpenCabinet", "OpenDrawer", "PickPlaceCounterToCabinet",
        "PickPlaceDrawerToCounter", "TurnOnSinkFaucet",
    ]
    assert config["task_sets"]["all17"] == "all"


def test_cuda_is_initialized_or_reported_missing_before_any_memory_statistics(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        script.prepare_device(torch.device("cuda:0"))
    script.prepare_device(torch.device("cpu"))
