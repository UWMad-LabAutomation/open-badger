"""The ResNet-18 state-value critic, on a tiny randomly initialized ResNet on CPU."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("transformers")
from transformers import ResNetConfig, ResNetModel  # noqa: E402

from open_badger.config import load_training_config  # noqa: E402
from open_badger.models import ImageCritic, ModelRegistry, ResNet18ImageCritic, ValueCritic  # noqa: E402
from open_badger.models.critics.weighting import phase_ratios  # noqa: E402
from open_badger.training.loop import evaluate  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
KEYS = ["cam.a", "cam.b", "cam.c"]
STATE_DIM = 3
NUM_BINS = 11
FEATURES = 16


class TinyResNetCritic(ResNet18ImageCritic):
    def load_encoder(self, checkpoint_config):
        return ResNetModel(
            ResNetConfig(embedding_size=8, hidden_sizes=[8, FEATURES], depths=[1, 1], layer_type="basic")
        )


def config(strategy="full_finetune", **overrides):
    settings = {
        "model": {"name": "tiny_resnet", "checkpoint": {"repo_id": "unused"}},
        "runtime": {"device": "cpu", "dtype": "float32"},
        "data": {"features": {"image_keys": KEYS, "state_dim": STATE_DIM}},
        # Class c is the return -2c.
        "value": {"num_bins": NUM_BINS, "step_penalty": 1.0, "failure_penalty": 10.0, "max_episode_length": 10},
        "input": {"image_size": [32, 32], "fusion_hidden_dim": 8, "autocast_bf16": False, "task_names": ["A", "B"]},
        "supervision_weighting": {"profile": "uniform", "ramp_frames": 4, "onsets": {"A": 10, "B": None}},
        "finetuning": {
            "selected_strategy": strategy,
            "optimizer": {"learning_rate": 1.0e-4},
            "strategies": {"full_finetune": {"train_mode": "full"}, "head_only": {"train_mode": "head"}},
        },
    }
    settings.update(overrides)
    return settings


def batch(frames=(0, 11, 14, 30), tasks=(0, 0, 0, 0)):
    size = len(frames)
    images = torch.rand(size, 3, 40, 40)
    return {
        **{key: images.flip(-1) if key == "cam.b" else images for key in KEYS},
        "observation.state": torch.randn(size, STATE_DIM),
        "return_class": torch.tensor([0, 5, 10, 3][:size]),
        "return": torch.tensor([0.0, -10.0, -20.0, -6.0][:size]),
        "success": torch.tensor([True, True, False, False][:size]),
        "task_id": torch.tensor(tasks),
        "frame_index": torch.tensor(frames),
    }


def test_critic_is_a_registered_image_value_critic():
    assert ModelRegistry.get("resnet18_image_critic") is ResNet18ImageCritic
    assert issubclass(ResNet18ImageCritic, ImageCritic) and issubclass(ResNet18ImageCritic, ValueCritic)


def test_architecture_is_fusion_then_a_single_linear_head():
    model = TinyResNetCritic(config())

    fusion, head = list(model.fusion), model.value_head
    assert [type(layer) for layer in fusion] == [torch.nn.Linear, torch.nn.LayerNorm, torch.nn.GELU]
    assert fusion[0].in_features == len(KEYS) * FEATURES + STATE_DIM and fusion[0].out_features == 8
    assert isinstance(head, torch.nn.Linear) and (head.in_features, head.out_features) == (8, NUM_BINS)
    assert not model.resize_antialias


def test_forward_returns_a_distribution_over_the_return_classes():
    model = TinyResNetCritic(config())

    outputs = model(model.preprocess_batch(batch()))

    assert outputs["logits"].shape == (4, NUM_BINS)
    assert torch.allclose(outputs["probabilities"].sum(-1), torch.ones(4), atol=1e-5)


def test_loss_is_the_cross_entropy_of_the_return_class():
    model = TinyResNetCritic(config()).eval()
    inputs = batch()

    result = model.training_step(inputs)

    logits = model(model.preprocess_batch(inputs))["logits"]
    assert torch.allclose(result["loss"], F.cross_entropy(logits, inputs["return_class"]))
    assert {"accuracy", "expected_return_mae", "normalized_return_mae", "support_normalized_return_mae"} <= set(
        result["metrics"]
    )


def test_full_finetune_trains_the_encoder_and_head_and_head_only_freezes_the_encoder():
    full = TinyResNetCritic(config("full_finetune"))
    groups = full.optimizer_parameter_groups()
    full.training_step(batch())["loss"].backward()

    assert len(groups) == 2
    assert {id(p) for p in full.fusion.parameters()} <= {id(p) for p in groups[1]["params"]}
    assert all(p.grad is not None for p in full.encoder.parameters() if p.requires_grad)

    head = TinyResNetCritic(config("head_only"))
    head.training_step(batch())["loss"].backward()

    assert all(not p.requires_grad for p in head.encoder.parameters())
    assert head.fusion[0].weight.grad is not None and head.value_head.weight.grad is not None


def test_validation_reports_the_error_by_divergence_phase():
    model = TinyResNetCritic(config())
    groups = {"A/rollout/success": [batch()], "A/human/success": [batch()]}
    pools = {"autonomous": ["A/rollout/success"]}

    metrics = phase_ratios(evaluate(model, groups, device="cpu", pools=pools))

    # Task A has onset 10 and a window of 4: frames 0 are before it, 11 inside it, 14 and 30 after it.
    assert metrics["val_autonomous/pre_fraction"] == pytest.approx(0.25)
    assert metrics["val_autonomous/transition_fraction"] == pytest.approx(0.25)
    assert metrics["val_autonomous/post_fraction"] == pytest.approx(0.5)
    assert "val_autonomous/post_expected_return_mae" in metrics and "val/expected_return_mae" in metrics


def test_training_steps_report_no_phase_numerators():
    metrics = TinyResNetCritic(config()).training_step(batch())["metrics"]

    assert not [name for name in metrics if name.startswith("phase_")]


def test_supervision_normalizer_is_fixed_and_recorded():
    model = TinyResNetCritic(config())

    assert model.configure_supervision(torch.tensor([0, 1]), torch.tensor([0, 5])) == 1.0
    assert model.supervision_identity()["normalizer"] == 1.0 and model.supervision_identity()["profile"] == "uniform"


def test_checkpoint_round_trips_the_whole_network():
    model = TinyResNetCritic(config())
    name, tensors = model.training_checkpoint_artifact()
    assert name == "model.safetensors" and {"fusion.0.weight", "value_head.weight"} <= set(tensors)

    other = TinyResNetCritic(config())
    other.load_training_checkpoint_artifact(name, tensors)

    assert torch.equal(other.fusion[0].weight, model.fusion[0].weight)
    assert torch.equal(other.encoder.embedder.embedder.convolution.weight, model.encoder.embedder.embedder.convolution.weight)


def test_invalid_configuration_and_inputs_are_rejected():
    with pytest.raises(ValueError, match="state_dim"):
        TinyResNetCritic(config(data={"features": {"image_keys": KEYS}}))
    with pytest.raises(ValueError, match="task_names"):
        TinyResNetCritic(config(input={"image_size": [32, 32]}))
    model = TinyResNetCritic(config())
    with pytest.raises(TypeError, match="observation.state"):
        model.preprocess_batch({**batch(), "observation.state": torch.randn(4, STATE_DIM + 1)})


def test_shipped_job_trains_under_the_conditions_of_the_jepa_critic():
    resnet_model, resnet_data = load_training_config(REPO / "configs/training/critics/image/resnet18.yaml")
    jepa_model, jepa_data = load_training_config(
        REPO / "configs/training/critics/latent/state_value.yaml",
        data_config_path=REPO / "configs/data/robocasa_latents_jepa_critic_1.yaml",
    )

    assert resnet_model["model"]["name"] == "resnet18_image_critic"
    assert resnet_model["finetuning"]["selected_strategy"] == "full_finetune"
    for key in ("num_bins", "step_penalty", "failure_penalty", "max_episode_length"):
        assert resnet_model["value"][key] == jepa_model["value"][key]
    assert resnet_model["supervision_weighting"] == jepa_model["supervision_weighting"]
    assert resnet_model["input"]["task_names"] == jepa_model["input"]["task_names"]
    for key in ("epochs", "gradient_accumulation_steps", "seed", "validation"):
        assert resnet_model["training"][key] == jepa_model["training"][key]
    assert resnet_model["training"]["checkpointing"] == jepa_model["training"]["checkpointing"]
    for key in ("source", "split", "validation", "features"):
        assert resnet_data[key] == jepa_data[key]
    assert not jepa_data.get("source_filter") and not resnet_data.get("source_filter")
    assert resnet_data["loader"]["batch_size"] == jepa_data["loader"]["batch_size"] == 64
    assert resnet_data["anchors"]["stride"] == jepa_data["latents"]["anchor_stride"] == 16
    assert resnet_data["sampling"]["action_horizon"] == 0 and resnet_data["sampling"]["observation_history_steps"] == 1
