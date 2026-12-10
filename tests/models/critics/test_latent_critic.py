"""Latent critics: Q and V over cached V-JEPA latents, the factorized variant and divergence-weighted supervision."""

import json
from pathlib import Path

import pytest
import torch
from latent_critic_fixtures import (
    make_batch,
    make_config,
    make_critic,
)

from open_badger.config import load_training_config
from open_badger.data.returns import ground_truth_return, reconstruct_return
from open_badger.models import FactorizedLatentCritic, LatentCritic, ModelRegistry
from open_badger.training.checkpointing import TrainingCheckpointManager
from open_badger.training.loop import build_optimizer, evaluate, train


@pytest.fixture
def critic(tmp_path):
    def make(use_actions=True, **predictive):
        torch.manual_seed(0)
        return ModelRegistry.build_from_config(make_config(tmp_path, use_actions, **predictive))

    return make


def logits(model, batch):
    with torch.no_grad():
        return model(model.preprocess_batch(batch))["logits"]


def test_outputs_and_prediction_shapes(critic):
    model = critic().eval()
    batch = make_batch()
    outputs = model(model.preprocess_batch(batch))
    assert isinstance(model, LatentCritic)
    assert outputs["logits"].shape == (4, 201)
    assert torch.allclose(outputs["probabilities"].sum(-1), torch.ones(4))
    assert outputs["predicted_future"].shape == batch["future_latents"].shape


def test_q_depends_on_actions_but_not_on_padded_actions_or_the_future(critic):
    model = critic().eval()
    batch = make_batch()
    base = logits(model, batch)
    changed = dict(batch, action=batch["action"].clone())
    changed["action"][:, 0] += 1.0
    assert not torch.allclose(logits(model, changed), base)
    padded = dict(batch, action=batch["action"].clone())
    padded["action"][:, 2] += 5.0
    assert torch.allclose(logits(model, padded), base)
    future = dict(batch, future_latents=torch.zeros_like(batch["future_latents"]))
    assert torch.equal(logits(model, future), base)


def test_training_loss_adds_weighted_prediction_loss_and_evaluation_returns_q_loss(critic):
    model = critic().train()
    result = model.training_step(make_batch())
    metrics = result["metrics"]
    expected = metrics["loss_q"] + 0.1 * metrics["loss_pred"]
    assert result["loss"].item() == pytest.approx(expected, rel=1e-5)
    assert metrics["loss_pred_weighted"] == pytest.approx(0.1 * metrics["loss_pred"], rel=1e-5)
    assert metrics["loss_total"] == pytest.approx(expected, rel=1e-5)
    assert {"expected_return_mae", "pred_success_mass", "accuracy"} <= set(metrics)
    model.eval()
    result = model.training_step(make_batch())
    assert result["loss"].item() == pytest.approx(result["metrics"]["loss_q"], rel=1e-5)


def test_prediction_loss_uses_only_valid_targets(critic):
    model = critic().eval()
    batch = make_batch()
    inputs = model.preprocess_batch(batch)
    outputs = model(inputs)
    valid = batch["future_valid"]
    expected = (outputs["predicted_future"][valid] - batch["future_latents"][valid].float()).abs().mean()
    assert model._prediction_loss(inputs, outputs).item() == pytest.approx(expected.item(), rel=1e-5)
    none_valid = dict(batch, future_valid=torch.zeros(4, dtype=torch.bool))
    result = model.training_step(none_valid)
    assert "loss_pred" not in result["metrics"]


def test_zero_loss_weight_skips_the_decoder(critic):
    model = critic(loss_weight=0.0).train()
    result = model.training_step(make_batch())
    assert "predicted_future" not in result["outputs"] and "loss_pred" not in result["metrics"]
    assert result["loss"].item() == pytest.approx(result["metrics"]["loss_q"], rel=1e-5)


def test_gradients_reach_blocks_heads_and_decoder(critic):
    model = critic(dropout=0.0).train()
    model.training_step(make_batch())["loss"].backward()
    for name in ("blocks.0.cross_attn.q.weight", "value_head.0.weight", "decoder_out.weight",
                 "visual_proj.weight", "action_proj.weight", "task_embed.weight", "latents"):
        assert model.get_parameter(name).grad is not None, name
        assert model.get_parameter(name).grad.abs().sum() > 0, name


def test_gradient_diagnostics_report_on_schedule_without_touching_grad(critic):
    model = critic(gradient_diagnostics_every=2).train()
    first = model.training_step(make_batch())
    assert "grad_qp_cosine" not in first["metrics"]
    second = model.training_step(make_batch())
    assert all(p.grad is None for p in model.parameters())
    metrics = second["metrics"]
    assert -1.0 <= metrics["grad_qp_cosine"] <= 1.0
    for block in (0, 1):
        assert {f"grad_qp_dot_block{block}", f"grad_qp_cosine_block{block}",
                f"grad_weighted_pred_to_q_ratio_block{block}"} <= set(metrics)
    assert metrics["grad_qp_dot"] == pytest.approx(metrics["grad_qp_dot_block0"] + metrics["grad_qp_dot_block1"], rel=1e-4)


def test_state_and_action_normalization_uses_the_split_statistics(critic):
    model = critic()
    batch = make_batch(size=1)
    batch["observation.state"] = torch.tensor([[[1.0, 1.0, 7.0], [0.0, -1.0, 5.0]]])
    state = model.preprocess_batch(batch)["state"]
    assert state.tolist() == [[[0.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]]


def test_optimizer_and_checkpoint_cover_every_parameter(critic):
    model = critic()
    optimizer = build_optimizer(model, model.config)
    in_optimizer = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    assert in_optimizer == sum(p.numel() for p in model.parameters())

    name, tensors = model.training_checkpoint_artifact()
    assert name == "model.safetensors" and "state_q01" in tensors
    restored = critic()
    restored.load_training_checkpoint_artifact(name, tensors)
    batch = make_batch()
    assert torch.equal(logits(model.eval(), batch), logits(restored.eval(), batch))


def test_shipped_configs_compose():
    model_config, data_config = load_training_config(
        Path(__file__).resolve().parents[3] / "configs/training/train_vjepa_predictive_critic.yaml"
    )
    assert model_config["model"]["name"] == "latent_critic"
    assert data_config["sampling"]["observation_history_steps"] == 4
    assert data_config["sampling"]["observation_history_spacing_seconds"] == 0.2
    assert model_config["input"]["image_size"] == [256, 256]
    assert len(model_config["input"]["task_names"]) == 17
    assert model_config["predictive"]["loss_weight"] == 10.0


def test_droid_job_overrides_the_shared_predictive_variant():
    model_config, _ = load_training_config(
        Path(__file__).resolve().parents[3] / "configs/training/train_vjepa_predictive_critic_droid.yaml"
    )
    assert model_config["model"]["name"] == "latent_critic"
    assert model_config["input"]["image_size"] == [384, 384]
    assert model_config["input"]["task_names"] == ["put everything into the box"]
    assert model_config["training"]["validation"]["every_steps"] == 250
    assert model_config["finetuning"]["scheduler"]["warmup_steps"] == 70
    assert model_config["predictive"]["loss_weight"] == 10.0


def test_normalized_return_mae_is_the_mae_over_the_mean_absolute_return(critic):
    metrics = critic().eval().training_step(make_batch())["metrics"]
    assert metrics["normalized_return_mae"] == pytest.approx(metrics["expected_return_mae"] / 787.5, rel=1e-5)


def test_support_normalized_return_mae_divides_by_the_width_of_the_return_support(critic):
    model = critic().eval()
    metrics = model.training_step(make_batch())["metrics"]
    from open_badger.data.returns import ReturnConfig

    width = -ReturnConfig.from_mapping(model.config["value"]).min_return
    assert metrics["support_normalized_return_mae"] == pytest.approx(
        metrics["expected_return_mae"] / width, rel=1e-5
    )


def test_penalty_600_job_is_the_17_task_q_critic_with_only_the_intended_changes():
    import copy

    from open_badger.data.returns import (
        ReturnConfig,
        classes_to_returns,
        episode_returns,
        returns_to_classes,
    )

    root = Path(__file__).resolve().parents[3] / "configs/training"
    job, _ = load_training_config(root / "train_vjepa_predictive_critic_penalty600.yaml")
    expected, _ = load_training_config(root / "train_vjepa_predictive_critic.yaml")
    expected = copy.deepcopy(expected)
    expected["value"].update(failure_penalty=600.0, max_episode_length=1050)
    expected["training"]["gradient_accumulation_steps"] = 2
    expected["training"]["checkpointing"].update(save_every_steps=125, keep_last_n=30)
    expected["training"]["validation"]["every_steps"] = 125
    expected["training"]["logging"]["every_steps"] = 3
    expected["predictive"]["gradient_diagnostics_every"] = 25
    expected["finetuning"]["scheduler"]["warmup_steps"] = 180
    expected["data"]["loader"]["batch_size"] = 64
    assert job == expected
    assert job["model"]["name"] == "latent_critic" and job["predictive"]["loss_weight"] == 10.0
    assert "outcome_weight" not in job["value"] and "best_metric" not in job["training"]["checkpointing"]
    config = ReturnConfig.from_mapping(job["value"])
    assert config.min_return == -1650.0 and config.num_bins == 201
    # The longest labeled episode (1,050 frames) failing is the most negative target the data can hold.
    worst = episode_returns(1050, False, config).min()
    assert worst.item() == -1649.0 and returns_to_classes(worst, config).item() == 200
    assert classes_to_returns(torch.tensor(200), config).item() == -1650.0


def test_q_ignores_actions_when_they_are_not_an_input(critic):
    model = critic(use_actions=False).eval()
    batch = make_batch()
    assert not any("action" in name for name, _ in model.named_parameters())
    assert "action_q01" not in model.state_dict()
    changed = dict(batch, action=batch["action"] + 3.0)
    assert torch.equal(logits(model, changed), logits(model, batch))
    outputs = model(model.preprocess_batch(batch))
    assert outputs["logits"].shape == (4, 201)
    assert outputs["predicted_future"].shape == batch["future_latents"].shape


def test_value_only_critic_trains_and_round_trips(critic):
    model = critic(use_actions=False, dropout=0.0).train()
    model.training_step(make_batch())["loss"].backward()
    assert model.get_parameter("blocks.0.cross_attn.q.weight").grad.abs().sum() > 0
    name, tensors = model.training_checkpoint_artifact()
    restored = critic(use_actions=False)
    restored.load_training_checkpoint_artifact(name, tensors)
    with pytest.raises(ValueError):
        critic(use_actions=True).load_training_checkpoint_artifact(name, tensors)


REPO = Path(__file__).resolve().parents[3]


def factorized_batch(size=4):
    batch = make_batch(size)
    batch["steps_remaining"] = torch.tensor([0.0, 10.0, 525.0, 1049.0][:size])
    return batch


def test_registry_keeps_the_original_critic_and_adds_the_factorized_one(tmp_path):
    assert ModelRegistry.get("vjepa_predictive_q_critic") is LatentCritic
    assert ModelRegistry.get("vjepa_factorized_critic") is FactorizedLatentCritic
    assert isinstance(make_critic(tmp_path), FactorizedLatentCritic)


def test_duration_targets_count_the_steps_left_and_ignore_the_failure_penalty(tmp_path):
    model = make_critic(tmp_path)
    batch = factorized_batch()
    targets = model._duration_targets(batch, torch.device("cpu"))
    assert targets.tolist() == [0, 2, 100, 200]
    other = make_critic(tmp_path, failure_penalty=300.0)
    assert torch.equal(other._duration_targets(batch, torch.device("cpu")), targets)
    assert model.duration_grid[0] == 0 and model.duration_grid[-1] == -1050


def test_terminal_frame_has_zero_steps_and_only_failures_carry_the_penalty():
    terminal = ground_truth_return([0.0, 0.0], [True, False], 1200.0)
    assert terminal.tolist() == [0.0, -1200.0]
    assert ground_truth_return(7.0, True, 0.0).item() == -7.0
    assert ground_truth_return(7.0, False, 300.0).item() == -307.0


def test_outcome_target_is_episode_failure(tmp_path):
    model = make_critic(tmp_path).eval()
    batch = factorized_batch()
    outputs = model(model.preprocess_batch(batch))
    failed = torch.tensor([0.0, 0.0, 1.0, 1.0])
    manual = (torch.nn.functional.softplus(outputs["failure_logit"]) - failed * outputs["failure_logit"]).mean()
    assert model.outcome_loss(batch, outputs).item() == pytest.approx(manual.item(), rel=1e-5)
    assert torch.allclose(outputs["failure_probability"], torch.sigmoid(outputs["failure_logit"]))


def test_reconstructed_return_is_analytical_and_hard_variant_thresholds(tmp_path):
    model = make_critic(tmp_path)
    probabilities = torch.zeros(3, 201)
    probabilities[torch.arange(3), torch.tensor([0, 100, 200])] = 1.0
    outputs = {"probabilities": probabilities, "failure_probability": torch.tensor([0.2, 0.5, 0.9])}
    duration = model.duration_grid[[0, 100, 200]]
    assert model.expected_duration(outputs).tolist() == pytest.approx([0.0, 525.0, 1050.0])
    soft = model.reconstructed_return(outputs, 1200.0)
    assert torch.allclose(soft, duration - 1200.0 * torch.tensor([0.2, 0.5, 0.9]))
    hard = model.reconstructed_return(outputs, 600.0, hard=True)
    assert torch.allclose(hard, duration - 600.0 * torch.tensor([0.0, 1.0, 1.0]))
    assert torch.equal(model.reconstructed_return(outputs, 0.0), duration)
    assert torch.allclose(
        reconstruct_return(duration, outputs["failure_probability"], 1200.0), soft
    )


def test_the_failure_penalty_never_reaches_losses_gradients_or_predictions(tmp_path):
    results = []
    for penalty in (1200.0, 300.0):
        model = make_critic(tmp_path, failure_penalty=penalty, dropout=0.0).train()
        result = model.training_step(factorized_batch())
        result["loss"].backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        results.append((model, result, grad))
    (first, a, grad_a), (second, b, grad_b) = results
    assert a["loss"].item() == b["loss"].item()
    assert torch.equal(grad_a, grad_b)
    assert a["metrics"]["expected_return_mae"] != b["metrics"]["expected_return_mae"]
    batch = factorized_batch()
    first.eval(), second.eval()
    one, two = first(first.preprocess_batch(batch)), second(second.preprocess_batch(batch))
    for key in ("logits", "failure_logit", "failure_probability"):
        assert torch.equal(one[key], two[key])
    # Changing the penalty at inference only moves the reconstruction, by exactly delta * P(failure).
    low, high = first.reconstructed_return(one, 600.0), first.reconstructed_return(one, 1800.0)
    assert torch.allclose(low - high, 1200.0 * one["failure_probability"], atol=1e-4)
    assert torch.equal(one["logits"], first(first.preprocess_batch(batch))["logits"])


def test_training_loss_combines_duration_outcome_and_prediction(tmp_path):
    model = make_critic(tmp_path, outcome_weight=2.0).train()
    result = model.training_step(factorized_batch())
    m = result["metrics"]
    expected = m["loss_duration"] + 2.0 * m["loss_outcome"] + 0.1 * m["loss_pred"]
    assert result["loss"].item() == pytest.approx(expected, rel=1e-5)
    assert m["loss_total"] == pytest.approx(expected, rel=1e-5)
    assert m["loss_outcome_weighted"] == pytest.approx(2.0 * m["loss_outcome"], rel=1e-5)
    model.eval()
    result = model.training_step(factorized_batch())
    m = result["metrics"]
    assert result["loss"].item() == pytest.approx(m["loss_duration"] + 2.0 * m["loss_outcome"], rel=1e-5)
    assert {"accuracy", "expected_abs_bin_error", "expected_duration_mae", "outcome_accuracy", "brier",
            "mean_pred_failure_prob", "actual_failure_rate", "expected_return_mae",
            "expected_return_mae_hard", "expected_return_bucket_error"} <= set(m)
    assert m["actual_failure_rate"] == 0.5


def test_gradient_diagnostics_cover_every_objective_pair_and_block(tmp_path):
    model = make_critic(tmp_path, gradient_diagnostics_every=1).train()
    metrics = model.training_step(factorized_batch())["metrics"]
    for scope in ("", "_block0", "_block1"):
        for name in ("duration", "outcome", "pred"):
            assert metrics[f"grad_norm_{name}{scope}"] > 0
            assert metrics[f"grad_wnorm_{name}{scope}"] > 0
        for pair in ("duration_outcome", "duration_pred", "outcome_pred"):
            assert -1.0 - 1e-5 <= metrics[f"grad_cos_{pair}{scope}"] <= 1.0 + 1e-5
        for ratio in ("outcome_to_duration", "pred_to_duration", "pred_to_outcome"):
            assert metrics[f"grad_ratio_{ratio}{scope}"] > 0
    assert metrics["grad_wnorm_pred"] == pytest.approx(0.1 * metrics["grad_norm_pred"], rel=1e-5)
    assert all(p.grad is None for p in model.parameters())


def test_checkpoint_snapshots_are_kept_outside_the_rolling_set(tmp_path):
    model = make_critic(tmp_path)
    manager = TrainingCheckpointManager(tmp_path / "ckpt", keep_last_n=1, identity={"run": "x"})
    optimizer = torch.optim.AdamW(model.parameters())
    manager.save_snapshot("best", model, step=5, metrics={"val/expected_return_mae": 3.0})
    manager.save(model, optimizer, step=10)
    manager.save(model, optimizer, step=20)
    assert (tmp_path / "ckpt" / "best" / "metadata.json").is_file()
    assert manager.snapshot_metrics("best") == {"val/expected_return_mae": 3.0}
    assert manager.snapshot_metrics("missing") == {}
    manager.save_snapshot("best", model, step=15, metrics={"val/expected_return_mae": 2.0})
    info = json.loads((tmp_path / "ckpt" / "best" / "metadata.json").read_text())
    assert info["step"] == 15 and info["metrics"]["val/expected_return_mae"] == 2.0
    with pytest.raises(ValueError):
        manager.save_snapshot("checkpoint-00000001", model, step=1)
    assert (tmp_path / "ckpt" / "best").stat().st_mode & 0o777 == 0o755


def test_training_loop_reports_each_validation_to_the_hook():
    class Tiny(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def training_step(self, batch):
            return {"loss": (self.w - batch["x"]).square().mean(), "metrics": {}}

    seen = []
    model = Tiny()
    train(
        model, [{"x": torch.ones(2)}], torch.optim.SGD(model.parameters(), lr=0.1), max_steps=4,
        validate=lambda: {"val/m": 1.0}, validate_every_steps=2,
        after_validate=lambda step, metrics: seen.append((step, dict(metrics))),
    )
    assert seen == [(2, {"val/m": 1.0}), (4, {"val/m": 1.0})]


def test_job_overrides_apply_to_the_data_config_too(tmp_path):
    (tmp_path / "model.yaml").write_text("finetuning: {strategies: {full: {}}}\n")
    (tmp_path / "data.yaml").write_text("loader: {batch_size: 32, shuffle: true}\n")
    (tmp_path / "job.yaml").write_text(
        "model: {config: model.yaml, strategy: full}\n"
        "data: {config: data.yaml, overrides: {loader: {batch_size: 64}}}\n"
    )
    _, data = load_training_config(tmp_path / "job.yaml")
    assert data["loader"] == {"batch_size": 64, "shuffle": True}


def test_shipped_factorized_job_composes_and_leaves_the_baseline_alone():
    model, data = load_training_config(REPO / "configs/training/train_vjepa_factorized_critic.yaml")
    assert model["model"]["name"] == "factorized_latent_critic"
    assert data["loader"]["batch_size"] == 64 and model["training"]["gradient_accumulation_steps"] == 2
    assert model["value"]["max_episode_length"] == 1050 and model["value"]["outcome_weight"] == 1.0
    assert model["value"]["failure_penalty"] == 1200.0 and model["value"]["num_bins"] == 201
    assert model["predictive"]["loss_weight"] == 10.0 and model["predictive"]["gradient_diagnostics_every"] == 25
    assert model["training"]["checkpointing"]["best_metric"] == "val/expected_return_mae"
    assert model["training"]["validation"]["every_steps"] == model["training"]["checkpointing"]["save_every_steps"] == 125
    assert model["training"]["logging"]["every_steps"] == 3
    assert model["finetuning"]["scheduler"]["warmup_steps"] == 180
    assert model["finetuning"]["optimizer"]["learning_rate"] == 3.0e-4
    assert model["training"]["epochs"] == 5 and len(model["input"]["task_names"]) == 17
    assert data["latents"]["cache_dir"] == "datasets/robocasa-atomic-17-vjepa256"
    baseline, baseline_data = load_training_config(REPO / "configs/training/train_vjepa_predictive_critic.yaml")
    assert baseline["model"]["name"] == "latent_critic"
    assert baseline_data["loader"]["batch_size"] == 32 and baseline["value"]["max_episode_length"] == 1200
    assert "best_metric" not in baseline["training"]["checkpointing"]


def test_state_only_job_differs_from_the_action_job_only_in_the_action_input():
    with_actions, data = load_training_config(REPO / "configs/training/train_vjepa_factorized_critic.yaml")
    state_only, state_data = load_training_config(
        REPO / "configs/training/train_vjepa_factorized_critic_state_only.yaml"
    )
    assert with_actions["input"]["use_actions"] is True and state_only["input"]["use_actions"] is False
    with_actions["input"]["use_actions"] = False
    assert with_actions == state_only and data == state_data


WEIGHTING = {"profile": "onset_ramp", "normalization": "global_mean", "min_weight": 0.25, "ramp_frames": 32,
             "onsets": {"A": 32, "B": None}}


def weighted_critic(tmp_path, weighting=WEIGHTING, **predictive):
    config = make_config(tmp_path, use_actions=False, **predictive)
    if weighting is not None:
        config["supervision_weighting"] = weighting
    torch.manual_seed(0)
    return ModelRegistry.build_from_config(config)


def batch_with_frames(frames=(0, 32, 64, 0)):
    batch = make_batch()
    batch["frame_index"] = torch.tensor(frames)
    return batch


def anchors():
    return torch.tensor([0, 0, 0, 1, 1]), torch.tensor([0, 16, 32, 0, 16])


def test_training_loss_is_the_normalized_weighted_value_loss_plus_the_prediction_term(tmp_path):
    model = weighted_critic(tmp_path).train()
    normalizer = model.configure_supervision(*anchors())
    assert normalizer == pytest.approx((0.25 + 0.25 + 0.625 + 1.0 + 1.0) / 5)
    batch = batch_with_frames()
    torch.manual_seed(1)
    result = model.training_step(batch)
    outputs = result["outputs"]
    # task ids [0, 1, 0, 1] at frames (0, 32, 64, 0): A@0 is 0.25, B is uniform, A@64 is past its onset window
    weights = torch.tensor([0.25, 1.0, 1.0, 1.0])
    ce = torch.nn.functional.cross_entropy(outputs["logits"].float(), batch["return_class"], reduction="none")
    value = (weights * ce).mean() / normalizer
    expected = value + model.loss_weight * result["metrics"]["loss_pred"]
    assert result["loss"].item() == pytest.approx(expected.item(), rel=1e-5)
    assert result["metrics"]["loss_q_weighted"] == pytest.approx(value.item(), rel=1e-5)
    assert result["metrics"]["loss_q"] == pytest.approx(ce.mean().item(), rel=1e-5)
    assert result["metrics"]["supervision_weight_mean"] == pytest.approx(weights.mean().item())


def test_evaluation_is_unweighted_and_reports_no_weighted_loss(tmp_path):
    model = weighted_critic(tmp_path)
    model.configure_supervision(*anchors())
    batch = batch_with_frames()
    result = evaluate(model, {"all": [batch]})
    plain = weighted_critic(tmp_path, weighting=None).eval()
    with torch.no_grad():
        expected = plain.training_step(batch)["loss"]
    assert result["val/loss"] == pytest.approx(expected.item(), rel=1e-5)
    assert result["val/loss_q"] == pytest.approx(result["val/loss"], rel=1e-6)
    assert "val/loss_q_weighted" not in result


def test_unweighted_critic_and_uniform_profile_match_the_original_loss(tmp_path):
    batch = batch_with_frames()
    plain = weighted_critic(tmp_path, weighting=None).train()
    uniform = weighted_critic(tmp_path, weighting={"profile": "uniform"}).train()
    uniform.configure_supervision(*anchors())
    torch.manual_seed(2)
    a = plain.training_step(batch)["loss"].item()
    torch.manual_seed(2)
    b = uniform.training_step(batch)["loss"].item()
    assert a == pytest.approx(b, rel=1e-5)
    assert plain.supervision is None and plain.configure_supervision(*anchors()) is None


def test_training_needs_the_normalizer_and_it_is_part_of_the_identity(tmp_path):
    model = weighted_critic(tmp_path).train()
    with pytest.raises(RuntimeError, match="configure_supervision"):
        model.training_step(batch_with_frames())
    model.configure_supervision(*anchors())
    identity = model.supervision_identity()
    assert identity["normalizer"] == model.weight_normalizer and identity["onsets"] == {"A": 32, "B": None}
    assert weighted_critic(tmp_path, weighting=None).supervision_identity() is None


def test_evaluation_reports_phase_numerators_that_pool_to_per_phase_means(tmp_path):
    from open_badger.models.critics.weighting import phase_ratios

    model = weighted_critic(tmp_path)
    model.configure_supervision(*anchors())
    batch = batch_with_frames((0, 32, 64, 0))  # tasks A, B, A, B: A has onset 32 (window [16, 48])
    metrics = phase_ratios(evaluate(model, {"first": [batch], "second": [batch_with_frames((16, 0, 80, 0))]}))
    with torch.no_grad():
        outputs = model.eval()(model.preprocess_batch(batch))
        probabilities = outputs["probabilities"].float()
    target = batch["return_class"]
    bins = torch.arange(model.num_value_bins)
    error = ((probabilities * bins).sum(-1) - target).abs()
    # first batch: A@0 is pre, A@64 is post, B has no phase; second: A@16 transition, A@80 post
    assert metrics["val/pre_fraction"] == pytest.approx(1 / 8) and metrics["val/post_fraction"] == pytest.approx(2 / 8)
    assert metrics["val/pre_expected_abs_bin_error"] == pytest.approx(error[0].item(), rel=1e-4)
    assert metrics["val/post_cross_entropy"] > 0 and "val/first/transition_fraction" not in metrics
    assert metrics["val/second/transition_fraction"] == pytest.approx(1 / 4)
    uniform = weighted_critic(tmp_path, weighting={"profile": "uniform"})
    uniform.configure_supervision(*anchors())
    assert not [k for k in evaluate(uniform, {"all": [batch]}) if "phase_" in k]


def test_uniform_profile_with_onsets_trains_on_the_plain_loss_and_still_reports_phases(tmp_path):
    batch = batch_with_frames()
    plain = weighted_critic(tmp_path, weighting=None).train()
    uniform = weighted_critic(tmp_path, weighting={"profile": "uniform", "ramp_frames": 32, "onsets": {"A": 32, "B": None}}).train()
    uniform.configure_supervision(*anchors())
    torch.manual_seed(2)
    a = plain.training_step(batch)
    torch.manual_seed(2)
    b = uniform.training_step(batch)
    assert b["loss"].dtype == a["loss"].dtype and b["loss"].item() == pytest.approx(a["loss"].item(), rel=1e-6)
    assert "loss_q_weighted" not in b["metrics"] and "supervision_weight_mean" not in b["metrics"]
    assert [k for k in evaluate(uniform, {"all": [batch]}) if "phase_pre_frac" in k]
