"""Image-encoder value critics (DINOv2, V-JEPA 2.1) with tiny stand-in encoders on CPU."""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import pytest
import torch
from torch import nn

from open_badger.models import (
    DINOv2ValueCritic,
    ModelRegistry,
    VJEPA21ValueCritic,
    ValueCritic,
)
from open_badger.models.registry import ImageEncoderValueCritic
from open_badger.models import vjepa
from open_badger.training.training import load_training_config

REPO = Path(__file__).resolve().parents[2]
NUM_BINS = 11
KEYS = ["cam.a", "cam.b"]


class TinyEncoder(nn.Module):
    embed_dim = 4

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4)

    def forward(self, x):  # [N, 3, H, W] -> [N, tokens, 4]
        return self.proj(x.flatten(2).transpose(1, 2))[:, :5]


class TinyCritic(ImageEncoderValueCritic):
    model_name = "tiny_image_critic"

    def load_encoder(self, checkpoint_config):
        return TinyEncoder()

    def camera_feature_dim(self, encoder):
        return encoder.embed_dim

    def encode(self, pixel_values):
        return self.encoder(pixel_values).mean(dim=1)


def config(strategy="head_only", **overrides):
    settings = {
        "model": {"name": "tiny", "checkpoint": {"repo_id": "unused"}},
        "runtime": {"device": "cpu", "dtype": "float32"},
        "data": {"features": {"image_keys": KEYS}},
        "value": {"num_bins": NUM_BINS, "max_episode_length": 10, "failure_penalty": 10.0},
        "input": {"image_size": [8, 6]},
        "finetuning": {
            "selected_strategy": strategy,
            "optimizer": {"learning_rate": 1.0e-5, "value_head_learning_rate": 1.0e-3},
            "strategies": {
                "head_only": {"train_mode": "head"},
                "full_finetune": {"train_mode": "full"},
                "lora": {"train_mode": "lora"},
            },
        },
    }
    settings.update(overrides)
    return settings


def batch(size=3, dtype=torch.float32, height=8, width=6):
    frames = torch.rand(size, 3, height, width)
    if dtype == torch.uint8:
        frames = (frames * 255).to(torch.uint8)
    return {
        "cam.a": frames,
        "cam.b": frames.flip(-1),
        "return_class": torch.tensor([0, 5, 10][:size]),
        "success": torch.tensor([True, False, False][:size]),
    }


def test_critics_are_registered_value_critics():
    assert ModelRegistry.get("dinov2_value_critic") is DINOv2ValueCritic
    assert ModelRegistry.get("vjepa2_value_critic") is VJEPA21ValueCritic
    assert issubclass(DINOv2ValueCritic, ValueCritic) and issubclass(VJEPA21ValueCritic, ValueCritic)


def test_preprocess_stacks_resizes_and_normalizes_cameras():
    model = TinyCritic(config())
    inputs = {key: torch.full((2, 3, 16, 12), 255, dtype=torch.uint8) for key in KEYS}

    pixels = model.preprocess_batch(inputs)["pixel_values"]

    assert pixels.shape == (2, 2, 3, 8, 6)  # [batch, cameras, 3, H, W], resized to image_size
    mean, std = torch.tensor(model.image_mean), torch.tensor(model.image_std)
    expected = ((1.0 - mean) / std).view(1, 1, 3, 1, 1).expand_as(pixels)
    assert torch.allclose(pixels, expected, atol=1e-5)


def test_float_frames_in_unit_range_match_the_uint8_path():
    model = TinyCritic(config())
    frames = torch.randint(0, 256, (2, 3, 8, 6), dtype=torch.uint8)

    as_uint8 = model.preprocess_batch({key: frames for key in KEYS})["pixel_values"]
    as_float = model.preprocess_batch({key: frames.float() / 255 for key in KEYS})["pixel_values"]

    assert torch.allclose(as_uint8, as_float, atol=1e-6)


def test_forward_concatenates_cameras_into_one_linear_head():
    model = TinyCritic(config())

    outputs = model(model.preprocess_batch(batch()))

    assert model.value_head.in_features == len(KEYS) * TinyEncoder.embed_dim
    assert outputs["logits"].shape == (3, NUM_BINS)
    assert torch.allclose(outputs["probabilities"].sum(-1), torch.ones(3), atol=1e-5)


def test_head_only_freezes_the_encoder_and_trains_only_the_head():
    model = TinyCritic(config("head_only"))

    groups = model.optimizer_parameter_groups()
    result = model.training_step(batch())
    result["loss"].backward()

    assert len(groups) == 1 and groups[0]["lr"] == 1.0e-3
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.value_head.weight.grad is not None
    assert {"accuracy", "mean_abs_bin_error", "pred_success_mass"} <= set(result["metrics"])


def test_full_finetune_trains_encoder_and_head_at_their_own_rates():
    model = TinyCritic(config("full_finetune"))

    groups = model.optimizer_parameter_groups()
    model.training_step(batch())["loss"].backward()

    assert [group["lr"] for group in groups] == [1.0e-5, 1.0e-3]
    assert model.encoder.proj.weight.grad is not None


def test_checkpoint_artifacts_follow_the_strategy_and_round_trip():
    head = TinyCritic(config("head_only"))
    name, tensors = head.training_checkpoint_artifact()
    assert name == "value_head.safetensors"
    assert set(tensors) == {"value_head.weight", "value_head.bias"}

    full = TinyCritic(config("full_finetune"))
    full_name, full_tensors = full.training_checkpoint_artifact()
    assert full_name == "model.safetensors" and "encoder.proj.weight" in full_tensors

    other = TinyCritic(config("head_only"))
    other.load_training_checkpoint_artifact(name, tensors)
    assert torch.equal(other.value_head.weight, head.value_head.weight)
    with pytest.raises(ValueError, match="does not match"):
        other.load_training_checkpoint_artifact("model.safetensors", full_tensors)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="train_mode"):
        TinyCritic(config("lora"))
    with pytest.raises(KeyError, match="Unknown"):
        TinyCritic(config("missing"))
    with pytest.raises(ValueError, match="image_keys"):
        TinyCritic(config(data={"features": {}}))
    with pytest.raises(ValueError, match="checkpoint"):
        TinyCritic(config(model={"name": "tiny"}))


def test_malformed_inputs_are_rejected():
    model = TinyCritic(config())
    with pytest.raises(TypeError, match="cam.b"):
        model.preprocess_batch({"cam.a": torch.rand(2, 3, 8, 6), "cam.b": torch.rand(2, 8, 6)})
    with pytest.raises(ValueError, match="pixel_values"):
        model({"pixel_values": torch.rand(2, 1, 3, 8, 6)})


def test_dinov2_critic_pools_cls_and_mean_patch_tokens(monkeypatch):
    from transformers import Dinov2Config, Dinov2Model

    tiny = Dinov2Model(
        Dinov2Config(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, image_size=28, patch_size=14,
        )
    )
    monkeypatch.setattr(Dinov2Model, "from_pretrained", classmethod(lambda cls, *a, **k: tiny))
    settings = config(model={"name": "dinov2_value_critic", "checkpoint": {"repo_id": "facebook/dinov2-small"}})
    settings["input"] = {"image_size": [28, 28]}
    model = DINOv2ValueCritic(settings)
    pixels = torch.randn(2, 3, 28, 28)

    features = model.encode(pixels)
    hidden = tiny(pixel_values=pixels).last_hidden_state

    assert features.shape == (2, 32)
    assert torch.allclose(features, torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=-1))
    assert model.value_head.in_features == len(KEYS) * 32
    assert model(model.preprocess_batch(batch(height=28, width=28)))["logits"].shape == (3, NUM_BINS)


class FakeClipEncoder(nn.Module):
    embed_dim = 6

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 6)

    def forward(self, clip):  # [N, 3, 1, H, W]
        assert clip.ndim == 5 and clip.shape[2] == 1
        return self.proj(clip.flatten(2).transpose(1, 2))


def test_vjepa_critic_feeds_one_frame_clips_and_mean_pools_patch_tokens(monkeypatch):
    encoder = FakeClipEncoder()
    monkeypatch.setattr(vjepa, "load_vjepa2_1_encoder", lambda checkpoint: encoder)
    settings = config(model={"name": "vjepa2_value_critic", "checkpoint": {"revision": "abc"}})
    model = VJEPA21ValueCritic(settings)
    pixels = torch.randn(4, 3, 8, 6)

    features = model.encode(pixels)

    assert torch.allclose(features, encoder(pixels.unsqueeze(2)).mean(dim=1))
    assert model.value_head.in_features == len(KEYS) * 6
    assert model(model.preprocess_batch(batch()))["logits"].shape == (3, NUM_BINS)


@pytest.fixture
def fake_vjepa_repo(tmp_path, monkeypatch):
    code = tmp_path / "code"
    (code / "src" / "hub").mkdir(parents=True)
    (code / "src" / "hub" / "backbones.py").write_text(
        "import torch\n"
        "class _Encoder(torch.nn.Module):\n"
        "    embed_dim = 6\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.proj = torch.nn.Linear(3, 6)\n"
        "def _clean_backbone_key(state):\n"
        "    return {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}\n"
        "def vjepa2_1_vit_base_384(*, pretrained=True, **kwargs):\n"
        "    assert not pretrained\n"
        "    return _Encoder(), None\n"
    )
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        monkeypatch.delitem(sys.modules, name)
    yield code
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        sys.modules.pop(name, None)


def test_vjepa_loader_builds_the_encoder_and_loads_the_ema_weights(fake_vjepa_repo, tmp_path):
    source = torch.nn.Linear(3, 6)
    weights = tmp_path / "weights.pt"
    torch.save(
        {"ema_encoder": {"module.backbone.proj.weight": source.weight.detach(),
                         "module.backbone.proj.bias": source.bias.detach()}},
        weights,
    )

    encoder = vjepa.load_vjepa2_1_encoder({"code_dir": str(fake_vjepa_repo), "weights_path": str(weights)})

    assert torch.equal(encoder.proj.weight, source.weight)
    assert str(fake_vjepa_repo) not in sys.path


def test_vjepa_loader_needs_weights_and_a_pinned_revision(fake_vjepa_repo, tmp_path):
    with pytest.raises(ValueError, match="weights"):
        vjepa.load_vjepa2_1_encoder({"code_dir": str(fake_vjepa_repo)})
    with pytest.raises(ValueError, match="revision"):
        vjepa.load_vjepa2_1_encoder({"weights_path": "unused", "cache_dir": str(tmp_path)})


def test_vjepa_source_is_downloaded_once_and_unpacked_without_the_top_directory(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, destination):
        calls.append(url)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            data = b"print('hi')"
            info = tarfile.TarInfo("vjepa2-abc123/src/hub/backbones.py")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(buffer.getvalue())

    monkeypatch.setattr(vjepa, "_download", fake_download)

    target = vjepa.ensure_source("facebookresearch/vjepa2", "abc123", tmp_path)
    again = vjepa.ensure_source("facebookresearch/vjepa2", "abc123", tmp_path)

    assert target == again == tmp_path / "code" / "abc123"
    assert (target / "src" / "hub" / "backbones.py").is_file()
    assert calls == ["https://github.com/facebookresearch/vjepa2/archive/abc123.tar.gz"]


@pytest.mark.parametrize(
    ("job", "name"),
    [("train_dinov2_critic.yaml", "dinov2_value_critic"),
     ("train_vjepa2_critic.yaml", "vjepa2_value_critic")],
)
@pytest.mark.parametrize("strategy", ["head_only", "full_finetune"])
def test_training_configs_compose_for_both_strategies(job, name, strategy):
    model_config, data_config = load_training_config(REPO / "configs" / "training" / job, strategy=strategy)

    assert model_config["model"]["name"] == name
    assert model_config["finetuning"]["selected_strategy"] == strategy
    assert model_config["value"]["max_episode_length"] == 1200 and model_config["value"]["num_bins"] == 201
    assert data_config["features"]["image_keys"]
    assert ModelRegistry.get(name)


def test_training_loop_validation_and_schedule_work_with_an_encoder_critic():
    from open_badger.training.training import build_lr_schedule, build_optimizer, evaluate, train

    settings = config("head_only")
    model = TinyCritic(settings)
    encoder_before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    head_before = model.value_head.weight.detach().clone()
    torch.manual_seed(0)
    data = [batch(3)]
    optimizer = build_optimizer(model, settings)
    events = []

    class Recorder:
        def log_metrics(self, metrics, *, step):
            events.append((step, dict(metrics)))

        def close(self):
            pass

    result = train(
        model,
        data,
        optimizer,
        max_steps=30,
        log_every_steps=10,
        metric_logger=Recorder(),
        lr_schedule=build_lr_schedule(
            {"type": "cosine", "warmup_steps": 3, "decay_learning_rate": 1.0e-4},
            max_steps=30,
            peak_lr=1.0e-3,
        ),
        validate=lambda: evaluate(model, {"all": data}),
        validate_every_steps=15,
    )

    losses = [metrics["train/loss"] for _, metrics in events if "train/loss" in metrics]
    assert result.steps == 30 and losses[-1] < losses[0]
    assert any("val/loss" in metrics for _, metrics in events)
    assert all(torch.equal(v, model.encoder.state_dict()[k]) for k, v in encoder_before.items())
    assert not torch.equal(head_before, model.value_head.weight)


def test_parameter_audit_reports_a_frozen_encoder_without_problems():
    from open_badger.training.audit import summarize_optimizer, summarize_parameters
    from open_badger.training.training import build_optimizer

    for strategy, encoder_trains in (("head_only", False), ("full_finetune", True)):
        settings = config(strategy)
        model = TinyCritic(settings)

        summary = summarize_parameters(model)
        optimizer = summarize_optimizer(build_optimizer(model, settings), model)

        assert summary["violations"] == [] and optimizer["problems"] == []
        assert bool(summary["categories"]["vision"]["trainable"]) is encoder_trains
        assert summary["categories"]["value_head"]["trainable"] == 2 * 4 * NUM_BINS + NUM_BINS


def mlp_config(strategy="head_only", hidden=6, dtype="float32"):
    settings = config(strategy)
    settings["value"] = {**settings["value"], "head_hidden_dim": hidden}
    settings["runtime"] = {"device": "cpu", "dtype": dtype}
    return settings


def test_hidden_dim_builds_linear_gelu_linear_head_ending_in_the_bins():
    model = TinyCritic(mlp_config(hidden=6))

    first, activation, last = model.value_head
    outputs = model(model.preprocess_batch(batch()))

    assert (first.in_features, first.out_features) == (len(KEYS) * TinyEncoder.embed_dim, 6)
    assert isinstance(activation, torch.nn.GELU)
    assert (last.in_features, last.out_features) == (6, NUM_BINS)
    assert outputs["logits"].shape == (3, NUM_BINS)
    assert torch.allclose(outputs["probabilities"].sum(-1), torch.ones(3), atol=1e-5)


def test_mlp_head_stays_fp32_while_the_encoder_follows_the_runtime_dtype():
    model = TinyCritic(mlp_config(dtype="bfloat16"))

    assert {p.dtype for p in model.value_head.parameters()} == {torch.float32}
    assert model.encoder.proj.weight.dtype == torch.bfloat16
    assert model(model.preprocess_batch(batch()))["logits"].dtype == torch.float32


def test_every_mlp_layer_trains_under_the_head_group_and_is_the_only_head_only_artifact():
    model = TinyCritic(mlp_config("head_only"))

    groups = model.optimizer_parameter_groups()
    model.training_step(batch())["loss"].backward()
    name, tensors = model.training_checkpoint_artifact()

    assert len(groups) == 1 and groups[0]["lr"] == 1.0e-3 and len(groups[0]["params"]) == 4
    assert all(layer.weight.grad is not None for layer in (model.value_head[0], model.value_head[2]))
    assert name == "value_head.safetensors"
    assert set(tensors) == {f"value_head.{i}.{kind}" for i in (0, 2) for kind in ("weight", "bias")}


def test_a_linear_head_checkpoint_does_not_load_into_an_mlp_head():
    linear = TinyCritic(config("head_only"))
    mlp = TinyCritic(mlp_config("head_only"))
    name, tensors = linear.training_checkpoint_artifact()

    with pytest.raises(ValueError, match="do not match"):
        mlp.load_training_checkpoint_artifact(name, tensors)


@pytest.mark.parametrize("hidden", [0, -4])
def test_hidden_dim_must_be_positive(hidden):
    with pytest.raises(ValueError, match="head_hidden_dim"):
        TinyCritic(mlp_config(hidden=hidden))


def test_shipped_critic_configs_use_a_512_wide_hidden_head():
    import yaml

    for folder, name in (("vla", "qwen3.5-2b"), ("critics", "dinov2-small"), ("critics", "vjepa2.1-vitb")):
        loaded = yaml.safe_load((REPO / "configs" / "models" / folder / f"{name}.yaml").read_text())
        assert loaded["value"]["head_hidden_dim"] == 512
