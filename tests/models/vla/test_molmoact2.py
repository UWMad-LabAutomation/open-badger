"""MolmoAct2 adapter: preprocessing and fine-tuning strategies."""

from types import SimpleNamespace

import pytest
import torch
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
from torch import nn

from open_badger.data.schema import DatasetMetadata, FeatureMetadata
from open_badger.models import MolmoAct2
from open_badger.training.checkpointing import TrainingCheckpointManager


def make_metadata():
    return DatasetMetadata(
        dataset_id="demo/dataset",
        revision="rev-1",
        fps=10.0,
        total_frames=2,
        total_episodes=1,
        features={
            "observation.state": FeatureMetadata(
                "observation.state", "state", (2,), "float32"
            ),
            "action": FeatureMetadata("action", "action", (2,), "float32"),
            "observation.images.front": FeatureMetadata(
                "observation.images.front", "image", (3, 2, 2), "uint8"
            ),
        },
        stats={"observation.state": {}, "action": {}},
    )


def make_uninitialized_model():
    model = MolmoAct2.__new__(MolmoAct2)
    torch.nn.Module.__init__(model)
    model.policy = SimpleNamespace(
        config=SimpleNamespace(
            normalization_mapping={
                "STATE": SimpleNamespace(name="QUANTILES"),
                "ACTION": SimpleNamespace(name="QUANTILES"),
            }
        ),
        predict_action_chunk=lambda inputs, **kwargs: torch.ones(1, 10, 2),
    )
    model.image_keys = ["observation.images.front"]
    model.state_dim = 2
    model.action_dim = 2
    model.max_action_dim = 32
    model.action_horizon = 2
    model.history_length = 1
    model.mask_action_horizon_padding = True
    model.device = torch.device("cpu")
    model.norm_tag = None
    model.preprocessor = None
    model.postprocessor = None
    model._configured_dataset_metadata = None
    model._configured_native_metadata = None
    model.num_flow_matching_steps = 8
    return model


def test_preprocess_batch_uses_official_pipeline_and_normalizes_uint8_images(monkeypatch):
    import lerobot.policies

    observed = {}

    def processor(batch):
        observed.update(batch)
        return batch

    def make_processors(policy_config, *, dataset_stats, dataset_meta):
        assert policy_config.normalization_mapping["STATE"].name == "QUANTILES"
        assert dataset_stats == make_metadata().stats
        assert dataset_meta == "native-metadata"
        return processor, object()

    monkeypatch.setattr(lerobot.policies, "make_pre_post_processors", make_processors)
    model = make_uninitialized_model()
    metadata = make_metadata()
    model.configure_dataset(metadata, native_metadata="native-metadata")

    batch = {
        "observation.state": torch.tensor([[0.1, 0.2]]),
        "observation.images.front": torch.tensor(
            [[[[0, 255], [128, 64]], [[0, 255], [128, 64]], [[0, 255], [128, 64]]]],
            dtype=torch.uint8,
        ),
        "action": torch.ones(1, 2, 2),
        "task": ["pick"],
    }

    processed = model.preprocess_batch(batch)

    image = observed["observation.images.front"]
    assert image.dtype == torch.float32
    assert image[0, 0, 0, 1].item() == 1.0
    assert image[0, 0, 1, 0].item() == pytest.approx(128 / 255)
    assert observed["observation.state"].shape == (1, 2)
    assert observed["action"].shape == (1, 2, 2)
    assert processed["task"] == ["pick"]


def test_preprocess_batch_requires_dataset_processor():
    model = make_uninitialized_model()

    try:
        model.preprocess_batch(
            {
                "observation.state": torch.zeros(1, 2),
                "observation.images.front": torch.zeros(1, 3, 2, 2),
                "action": torch.zeros(1, 2, 2),
            }
        )
    except RuntimeError as exc:
        assert "configure_dataset" in str(exc)
    else:
        raise AssertionError("Expected preprocessing without dataset setup to fail.")


def test_observation_preprocessing_and_action_prediction_need_no_target(monkeypatch):
    import lerobot.policies

    observed = {}

    def processor(batch):
        observed.update(batch)
        return batch

    monkeypatch.setattr(
        lerobot.policies,
        "make_pre_post_processors",
        lambda *args, **kwargs: (processor, object()),
    )
    model = make_uninitialized_model()
    model.configure_dataset(make_metadata())
    batch = {
        "observation.state": torch.tensor([[0.1, 0.2]]),
        "observation.images.front": torch.full((1, 3, 2, 2), 255, dtype=torch.uint8),
        "task": ["pick"],
    }

    actions = model.predict_action_chunk_from_batch(batch)

    assert actions.shape == (1, 10, 2)
    assert "action" not in observed
    assert observed["observation.images.front"].dtype == torch.float32
    assert torch.all(observed["observation.images.front"] == 1.0)


def configure_recording_model(monkeypatch):
    import lerobot.policies

    observed = {}

    def processor(batch):
        observed.update(batch)
        # Mirror the pinned packing step, which always emits an all-False mask.
        return {**batch, "action_horizon_is_pad": torch.zeros(batch["action"].shape[:2], dtype=torch.bool)}

    monkeypatch.setattr(
        lerobot.policies,
        "make_pre_post_processors",
        lambda *args, **kwargs: (processor, object()),
    )
    model = make_uninitialized_model()
    model.configure_dataset(make_metadata())
    return model, observed


def padded_batch():
    return {
        "observation.state": torch.zeros(2, 2),
        "observation.images.front": torch.zeros(2, 3, 2, 2),
        "action": torch.ones(2, 2, 2),
        "action_is_pad": torch.tensor([[False, False], [False, True]]),
        "task": ["pick", "pick"],
    }


def test_native_action_padding_mask_reaches_policy_loss_mask(monkeypatch):
    model, observed = configure_recording_model(monkeypatch)

    processed = model.preprocess_batch(padded_batch())

    assert observed["action_is_pad"].tolist() == [[False, False], [False, True]]
    assert processed["action_horizon_is_pad"].tolist() == [[False, False], [False, True]]


def test_action_padding_mask_can_reproduce_upstream_supervision(monkeypatch):
    model, _ = configure_recording_model(monkeypatch)
    model.mask_action_horizon_padding = False

    processed = model.preprocess_batch(padded_batch())

    assert not processed["action_horizon_is_pad"].any()


def test_action_padding_mask_must_match_action_chunk(monkeypatch):
    model, _ = configure_recording_model(monkeypatch)
    batch = padded_batch()
    batch["action_is_pad"] = torch.zeros(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="action_is_pad"):
        model.preprocess_batch(batch)


def test_observation_only_prediction_ignores_action_padding_mask(monkeypatch):
    import lerobot.policies

    observed = {}
    monkeypatch.setattr(
        lerobot.policies,
        "make_pre_post_processors",
        lambda *args, **kwargs: (lambda batch: observed.update(batch) or batch, object()),
    )
    model = make_uninitialized_model()
    model.configure_dataset(make_metadata())
    batch = padded_batch()
    del batch["action"]

    model.preprocess_observation_batch(batch)

    assert "action_is_pad" not in observed


def test_pinned_policy_loss_mask_zeroes_padded_action_steps():
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy

    # [batch, flow_timesteps, horizon, action_dim]
    loss = torch.ones(2, 3, 2, 4)
    masked = MolmoAct2Policy._apply_action_chunk_padding_mask(
        loss, torch.tensor([[False, False], [False, True]])
    )

    assert masked[0].sum().item() == 3 * 2 * 4
    assert masked[1, :, 0].sum().item() == 3 * 4
    assert masked[1, :, 1].sum().item() == 0


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.wq = nn.Linear(4, 4)
        self.transformer.other = nn.Linear(4, 4)
        self.vision_backbone = nn.Module()
        self.vision_backbone.patch_embedding = nn.Linear(4, 4)
        self.image_projector = nn.Linear(4, 4)
        self.multi_modal_projector = nn.Linear(4, 4)
        self.action_expert = nn.Module()
        self.action_expert.linear = nn.Linear(4, 4)


class TinyHFMolmoAct2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyBackbone()


class PolicyStrategyProbe(nn.Module):
    get_optim_params = MolmoAct2Policy.get_optim_params
    _apply_lora_adapters = MolmoAct2Policy._apply_lora_adapters
    _build_inner_lora_config = MolmoAct2Policy._build_inner_lora_config
    _get_inner_peft_targets = MolmoAct2Policy._get_inner_peft_targets
    _lora_target_modules = MolmoAct2Policy._lora_target_modules
    _validate_peft_config = MolmoAct2Policy._validate_peft_config
    _unfreeze_action_expert_parameters = MolmoAct2Policy._unfreeze_action_expert_parameters
    _freeze_vlm_parameters = MolmoAct2Policy._freeze_vlm_parameters
    _freeze_input_embeddings = MolmoAct2Policy._freeze_input_embeddings
    _enable_gradient_checkpointing = MolmoAct2Policy._enable_gradient_checkpointing

    def __init__(self, train_mode_vlm):
        super().__init__()
        self.model = TinyHFMolmoAct2()
        self.config = SimpleNamespace(
            train_mode_vlm=train_mode_vlm,
            checkpoint_path="base-checkpoint",
            lora_rank=2,
            lora_alpha=4,
            lora_dropout=0.0,
            lora_bias="none",
            optimizer_lr=1.0e-5,
            optimizer_vit_lr=5.0e-6,
            optimizer_connector_lr=4.0e-6,
            optimizer_action_expert_lr=5.0e-5,
        )

    def _hf_model(self):
        return self.model

    def _backbone(self):
        return self.model.model


def test_pinned_lerobot_action_expert_only_mode_freezes_non_expert_parameters():
    policy = PolicyStrategyProbe("freeze")

    policy._freeze_vlm_parameters()

    trainable_names = {
        name for name, parameter in policy.named_parameters() if parameter.requires_grad
    }
    assert trainable_names
    assert all("action_expert" in name for name in trainable_names)


def test_pinned_lerobot_lora_mode_trains_adapters_and_action_expert():
    policy = PolicyStrategyProbe("lora")

    policy._apply_lora_adapters()

    trainable_names = {
        name for name, parameter in policy.named_parameters() if parameter.requires_grad
    }
    assert any("transformer.wq.lora_" in name for name in trainable_names)
    assert any("vision_backbone.patch_embedding.lora_" in name for name in trainable_names)
    assert any("action_expert" in name for name in trainable_names)
    assert not any("transformer.other" in name for name in trainable_names)


def test_full_finetune_mode_leaves_non_embedding_backbone_parameters_trainable():
    policy = PolicyStrategyProbe("fft")

    trainable_names = {
        name for name, parameter in policy.named_parameters() if parameter.requires_grad
    }

    assert any("transformer.other.weight" in name for name in trainable_names)
    assert any("vision_backbone.patch_embedding.weight" in name for name in trainable_names)
    assert any("action_expert" in name for name in trainable_names)


def test_pinned_lerobot_freezes_input_embeddings_for_full_finetuning():
    policy = PolicyStrategyProbe("fft")
    policy.model.embedding = nn.Embedding(8, 4)
    policy.model.lm_head = nn.Linear(4, 8, bias=False)
    policy.model.get_input_embeddings = lambda: policy.model.embedding
    policy._backbone().get_input_embeddings = lambda: policy.model.embedding

    policy._freeze_input_embeddings()

    assert not policy.model.embedding.weight.requires_grad
    assert policy.model.lm_head.weight.requires_grad


def test_pinned_lerobot_gradient_checkpointing_enables_backbone_components():
    policy = PolicyStrategyProbe("fft")
    policy.config.gradient_checkpointing = True
    calls = []

    def enable_gradient_checkpointing(**kwargs):
        calls.append(kwargs)

    policy.model.gradient_checkpointing_enable = enable_gradient_checkpointing

    policy._enable_gradient_checkpointing()

    assert calls == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    assert policy._backbone().transformer.gradient_checkpointing
    assert policy._backbone().vision_backbone.gradient_checkpointing


def _make_checkpoint_model(strategy, *, action_expert_only=False):
    model = MolmoAct2.__new__(MolmoAct2)
    nn.Module.__init__(model)
    model.config = {
        "finetuning": {
            "selected_strategy": strategy,
            "action_expert_only": action_expert_only,
        }
    }
    model.policy = nn.Module()
    model.policy.base_vlm = nn.Linear(2, 2)
    model.policy.lora_adapter = nn.Linear(2, 2)
    model.policy.action_expert = nn.Linear(2, 2)
    for name, parameter in model.named_parameters():
        if action_expert_only:
            parameter.requires_grad = "action_expert" in name
        else:
            parameter.requires_grad = strategy == "full_finetune" or (
                strategy == "lora"
                and ("lora_adapter" in name or "action_expert" in name)
            )
    return model


def test_checkpoint_artifacts_match_each_finetuning_strategy():
    lora_model = _make_checkpoint_model("lora")
    lora_filename, lora_state = lora_model.training_checkpoint_artifact()
    assert lora_filename == "adapter_model.safetensors"
    assert all("base_vlm" not in name for name in lora_state)
    assert any("lora_adapter" in name for name in lora_state)
    assert any("action_expert" in name for name in lora_state)

    expert_model = _make_checkpoint_model("lora", action_expert_only=True)
    expert_filename, expert_state = expert_model.training_checkpoint_artifact()
    assert expert_filename == "action_expert.safetensors"
    assert all("action_expert" in name for name in expert_state)
    full_expert_model = _make_checkpoint_model("full_finetune", action_expert_only=True)
    full_expert_filename, full_expert_state = full_expert_model.training_checkpoint_artifact()
    assert full_expert_filename == "action_expert.safetensors"
    assert all("action_expert" in name for name in full_expert_state)

    full_model = _make_checkpoint_model("full_finetune")
    full_filename, full_state = full_model.training_checkpoint_artifact()
    assert full_filename == "model.safetensors"
    assert len(full_state) == len(full_model.state_dict())


def test_lora_checkpoint_round_trips_adapters_and_action_expert(tmp_path):
    source = _make_checkpoint_model("lora")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in source.parameters() if parameter.requires_grad]
    )
    manager = TrainingCheckpointManager(
        tmp_path / "checkpoints",
        keep_last_n=2,
        identity={"strategy": "lora", "dataset_id": "demo/data"},
    )
    parameters = dict(source.named_parameters())
    expected_trainable = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
        if name in parameters and parameters[name].requires_grad
    }
    checkpoint_path = manager.save(source, optimizer, step=1)

    restored = _make_checkpoint_model("lora")
    restored_optimizer = torch.optim.AdamW(
        [parameter for parameter in restored.parameters() if parameter.requires_grad]
    )
    manager.load("latest", restored, restored_optimizer)

    assert (checkpoint_path / "adapter_model.safetensors").is_file()
    assert all(
        torch.equal(value, restored.state_dict()[name])
        for name, value in expected_trainable.items()
    )


def test_lora_policy_uses_open_badger_learning_rates_for_actual_le_robot_groups():
    policy = PolicyStrategyProbe("lora")
    policy._apply_lora_adapters()
    adapter = MolmoAct2.__new__(MolmoAct2)
    nn.Module.__init__(adapter)
    adapter.config = {
        "finetuning": {
            "optimizer": {
                "language_learning_rate": 1.0e-5,
                "vision_learning_rate": 5.0e-6,
                "connector_learning_rate": 4.0e-6,
                "action_expert_learning_rate": 5.0e-5,
            }
        }
    }
    adapter.policy = policy

    groups = adapter.optimizer_parameter_groups()
    rates = {
        id(parameter): group["lr"]
        for group in groups
        for parameter in group["params"]
    }
    names_by_id = {id(parameter): name for name, parameter in policy.named_parameters()}
    lora_rate = next(
        rates[parameter_id]
        for parameter_id, name in names_by_id.items()
        if "transformer.wq.lora_A" in name
    )
    vision_rate = next(
        rates[parameter_id]
        for parameter_id, name in names_by_id.items()
        if "vision_backbone.patch_embedding.lora_A" in name
    )
    action_expert_rate = next(
        rates[parameter_id]
        for parameter_id, name in names_by_id.items()
        if "action_expert" in name and name.endswith("weight")
    )

    assert lora_rate == 1.0e-5
    assert vision_rate == 5.0e-6
    assert action_expert_rate == 5.0e-5


def test_full_finetune_optimizer_groups_separate_language_vision_connectors_and_expert():
    policy = PolicyStrategyProbe("fft")
    adapter = MolmoAct2.__new__(MolmoAct2)
    nn.Module.__init__(adapter)
    adapter.config = {
        "finetuning": {
            "optimizer": {
                "language_learning_rate": 1.0e-5,
                "vision_learning_rate": 5.0e-6,
                "connector_learning_rate": 4.0e-6,
                "action_expert_learning_rate": 5.0e-5,
            }
        }
    }
    adapter.policy = policy

    groups = adapter.optimizer_parameter_groups()
    rates = {
        id(parameter): group["lr"]
        for group in groups
        for parameter in group["params"]
    }

    assert rates[id(policy.model.model.transformer.other.weight)] == 1.0e-5
    assert rates[id(policy.model.model.vision_backbone.patch_embedding.weight)] == 5.0e-6
    assert rates[id(policy.model.model.image_projector.weight)] == 4.0e-6
    assert rates[id(policy.model.model.multi_modal_projector.weight)] == 4.0e-6
    assert rates[id(policy.model.model.action_expert.linear.weight)] == 5.0e-5


def test_molmoact2_optimizer_groups_use_configured_learning_rates():
    model = MolmoAct2.__new__(MolmoAct2)
    nn.Module.__init__(model)
    model.config = {
        "finetuning": {
            "optimizer": {
                "language_learning_rate": 1e-5,
                "vision_learning_rate": 5e-6,
                "connector_learning_rate": 4e-6,
                "action_expert_learning_rate": 5e-5,
            }
        }
    }

    class FakePolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_backbone = nn.Linear(2, 2)
            self.vision_backbone = nn.Linear(2, 2)
            self.connector = nn.Linear(2, 2)
            self.action_expert = nn.Linear(2, 2)

        def get_optim_params(self):
            return [
                {"params": [parameter], "lr": 5e-5}
                for parameter in self.parameters()
            ]

    model.policy = FakePolicy()

    groups = model.optimizer_parameter_groups()
    configured_lrs = {
        id(parameter): group["lr"]
        for group in groups
        for parameter in group["params"]
    }

    assert configured_lrs[id(model.policy.language_backbone.weight)] == 1e-5
    assert configured_lrs[id(model.policy.vision_backbone.weight)] == 5e-6
    assert configured_lrs[id(model.policy.connector.weight)] == 4e-6
    assert configured_lrs[id(model.policy.action_expert.weight)] == 5e-5
