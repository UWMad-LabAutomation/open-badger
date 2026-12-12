"""Latent critics: Q and V over cached V-JEPA latents, and divergence-weighted supervision."""

import json
from pathlib import Path

import pytest
import torch
from latent_critic_fixtures import (
    make_batch,
    make_config,
)

from open_badger.config import load_training_config
from open_badger.models import LatentCritic, ModelRegistry
from open_badger.training.checkpointing import TrainingCheckpointManager
from open_badger.training.loop import build_optimizer, evaluate, train


REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def critic(tmp_path):
    def make(use_actions=True, **latent):
        torch.manual_seed(0)
        return ModelRegistry.build_from_config(make_config(tmp_path, use_actions, **latent))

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
        Path(__file__).resolve().parents[3] / "configs/experiments/critic/jepa_state_value.yaml"
    )
    assert model_config["model"]["name"] == "latent_critic"
    assert data_config["sampling"]["observation_history_steps"] == 4
    assert data_config["sampling"]["observation_history_spacing_seconds"] == 0.2
    assert model_config["input"]["image_size"] == [256, 256]
    assert len(model_config["input"]["task_names"]) == 17
    assert model_config["latent"]["loss_weight"] == 10.0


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


def test_final_critic_return_support_covers_the_worst_failed_episode():
    from open_badger.data.returns import ReturnConfig, episode_returns

    job, _ = load_training_config(REPO / "configs/experiments/critic/jepa_state_value.yaml")
    config = ReturnConfig.from_mapping(job["value"])
    assert config.min_return == -2100.0 and config.num_bins == 201
    # The longest labeled episode (1,050 frames) failing is the most negative target the data can hold.
    assert episode_returns(1050, False, config).min().item() == -2099.0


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


def test_latent_critics_are_registered(tmp_path):
    assert ModelRegistry.get("latent_critic") is LatentCritic
    assert isinstance(ModelRegistry.build_from_config(make_config(tmp_path)), LatentCritic)


def test_checkpoint_snapshots_are_kept_outside_the_rolling_set(tmp_path):
    model = ModelRegistry.build_from_config(make_config(tmp_path))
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


WEIGHTING = {"profile": "onset_ramp", "normalization": "global_mean", "min_weight": 0.25, "ramp_frames": 32,
             "onsets": {"A": 32, "B": None}}


def weighted_critic(tmp_path, weighting=WEIGHTING, **latent):
    config = make_config(tmp_path, use_actions=False, **latent)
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
