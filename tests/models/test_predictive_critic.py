import json
from pathlib import Path

import pytest
import torch

from open_badger.models import ModelRegistry, VJEPAPredictiveQCritic
from open_badger.training.training import build_optimizer, load_training_config

CAMERAS, TOKENS, EMBED, HORIZON, HISTORY = 2, 4, 16, 3, 2


def make_config(tmp_path, use_actions=True, **predictive):
    stats = tmp_path / "split.json"
    stats.write_text(json.dumps({"stats": {
        "observation.state": {"q01": [0.0, -1.0, 5.0], "q99": [2.0, 1.0, 5.0]},
        "action": {"q01": [0.0, 0.0], "q99": [1.0, 1.0]},
    }}))
    return {
        "model": {"name": "vjepa_predictive_q_critic"},
        "runtime": {"device": "cpu", "dtype": "float32"},
        "training": {"gradient_accumulation_steps": 1},
        "value": {"num_bins": 201, "step_penalty": 1.0, "failure_penalty": 600.0,
                  "max_episode_length": 1200, "head_hidden_dim": 32},
        "input": {"image_size": [32, 32], "patch_size": 16, "tubelet_size": 2, "embed_dim": EMBED,
                  "task_names": ["A", "B"], "use_actions": use_actions},
        "predictive": {"width": 32, "depth": 2, "heads": 4, "ffn_dim": 64, "num_latents": 8,
                       "dropout": 0.1, "loss_weight": 0.1, **predictive},
        "finetuning": {"selected_strategy": "full_finetune", "optimizer": {"learning_rate": 3e-4},
                       "strategies": {"full_finetune": {"train_mode": "full"}}},
        "data": {"features": {"image_keys": ["a", "b"], "state_dim": 3, "action_dim": 2},
                 "sampling": {"action_horizon": HORIZON, "observation_history_steps": HISTORY},
                 "split": {"path": str(stats)}},
    }


def make_batch(size=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "latents": torch.randn(size, CAMERAS, TOKENS, EMBED, generator=generator).bfloat16(),
        "future_latents": torch.randn(size, CAMERAS, TOKENS, EMBED, generator=generator).bfloat16(),
        "future_valid": torch.tensor([True, False, True, True][:size]),
        "observation.state": torch.randn(size, HISTORY, 3, generator=generator),
        "action": torch.randn(size, HORIZON, 2, generator=generator),
        "action_is_pad": torch.tensor([[False, False, True]] * size),
        "task_id": torch.tensor([0, 1, 0, 1][:size]),
        "return_class": torch.tensor([0, 50, 100, 200][:size]),
        "return": torch.tensor([0.0, -450.0, -900.0, -1800.0][:size]),
        "success": torch.tensor([True, True, False, False][:size]),
    }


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
    assert isinstance(model, VJEPAPredictiveQCritic)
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
        Path(__file__).resolve().parents[2] / "configs/training/train_vjepa_predictive_critic.yaml"
    )
    assert model_config["model"]["name"] == "vjepa_predictive_q_critic"
    assert data_config["sampling"]["observation_history_steps"] == 4
    assert data_config["sampling"]["observation_history_spacing_seconds"] == 0.2
    assert model_config["input"]["image_size"] == [256, 256]
    assert len(model_config["input"]["task_names"]) == 17
    assert model_config["predictive"]["loss_weight"] == 10.0


def test_droid_job_overrides_the_shared_predictive_variant():
    model_config, _ = load_training_config(
        Path(__file__).resolve().parents[2] / "configs/training/train_vjepa_predictive_critic_droid.yaml"
    )
    assert model_config["model"]["name"] == "vjepa_predictive_q_critic"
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

    from open_badger.data.returns import ReturnConfig, classes_to_returns, episode_returns, returns_to_classes

    root = Path(__file__).resolve().parents[2] / "configs/training"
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
    assert job["model"]["name"] == "vjepa_predictive_q_critic" and job["predictive"]["loss_weight"] == 10.0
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
