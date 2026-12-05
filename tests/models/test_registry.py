from types import SimpleNamespace

import pytest
import torch

from open_badger.models import Model, ModelRegistry, MolmoAct2, RECAPValueCritic


class DummyModel(Model):
    def build_network(self) -> None:
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, inputs, **kwargs):
        return self.linear(inputs)

    def preprocess_batch(self, batch):
        return batch

    def compute_loss(self, batch, outputs):
        return torch.mean(outputs)


@ModelRegistry.register("demo")
class RegisteredDummyModel(DummyModel):
    pass


def test_registry_builds_registered_model():
    model = ModelRegistry.build("demo", {"device": "cpu", "dtype": "float32"})

    assert isinstance(model, DummyModel)
    assert model.model_name == "demo"
    assert model.device.type == "cpu"
    assert model.dtype == torch.float32


def test_registry_raises_for_unknown_model():
    try:
        ModelRegistry.get("missing-model")
    except KeyError:
        return

    raise AssertionError("Expected KeyError for an unknown model name.")


def test_model_training_step_runs_default_pipeline():
    model = RegisteredDummyModel({"device": "cpu", "dtype": "float32"})
    batch = torch.randn(4, 2)

    result = model.training_step(batch)

    assert "loss" in result
    assert "outputs" in result
    assert torch.is_tensor(result["loss"])


def test_model_default_optimizer_groups_contain_trainable_parameters():
    model = RegisteredDummyModel({"device": "cpu", "dtype": "float32"})
    model.linear.bias.requires_grad_(False)

    groups = model.optimizer_parameter_groups()

    assert groups == [{"params": [model.linear.weight]}]


def test_model_action_prediction_hook_is_optional_for_non_vla_models():
    model = RegisteredDummyModel({"device": "cpu", "dtype": "float32"})

    with pytest.raises(NotImplementedError, match="does not implement VLA"):
        model.predict_action_chunk_from_batch(torch.randn(1, 2))


def test_molmoact2_action_prediction_returns_batched_action_chunks():
    model = MolmoAct2.__new__(MolmoAct2)
    torch.nn.Module.__init__(model)
    model.action_dim = 2
    model.preprocess_observation_batch = lambda batch: batch
    model.forward = lambda inputs, **kwargs: torch.ones(1, 10, 2)

    actions = model.predict_action_chunk_from_batch(
        {"observation.state": torch.zeros(1, 2)}
    )

    assert actions.shape == (1, 10, 2)


def test_model_requires_preprocess_and_loss_hooks():
    class IncompleteModel(Model):
        def build_network(self) -> None:
            pass

        def forward(self, inputs, **kwargs):
            return inputs

    with pytest.raises(TypeError):
        IncompleteModel({"device": "cpu", "dtype": "float32"})


def _make_recap_value_critic():
    class TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 2048)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    model = RECAPValueCritic.__new__(RECAPValueCritic)
    torch.nn.Module.__init__(model)
    model.backbone = TinyBackbone()
    model.value_head = torch.nn.Linear(2048, 201)
    model.value_softmax = torch.nn.Softmax(dim=-1)
    model.return_key = "return"
    return model


def test_recap_value_critic_maps_time_to_completion_to_saturated_bins():
    classes = RECAPValueCritic.returns_to_classes(
        torch.tensor([0.0, 7.9, 200.0, 251.0, -3.0])
    )

    assert torch.equal(classes, torch.tensor([0, 7, 200, 200, 0]))


def test_recap_value_critic_training_step_returns_probabilities_and_backpropagates():
    model = _make_recap_value_critic()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        "return": torch.tensor([2, 250]),
    }

    result = model.training_step(batch)

    assert result["outputs"]["logits"].shape == (2, 201)
    assert torch.allclose(
        result["outputs"]["probabilities"].sum(dim=-1),
        torch.ones(2),
    )
    result["loss"].backward()
    assert model.value_head.weight.grad is not None
    assert model.backbone.embedding.weight.grad is not None


def test_recap_value_critic_is_registered():
    assert ModelRegistry.get("recap_value_critic") is RECAPValueCritic
