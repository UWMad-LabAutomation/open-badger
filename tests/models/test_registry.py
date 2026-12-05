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


def test_default_training_step_reports_an_empty_metrics_mapping():
    model = DummyModel({"device": "cpu", "dtype": "float32"})

    result = model.training_step(torch.ones(1, 2))

    assert result["metrics"] == {}


def test_compute_metrics_hook_is_reported_as_python_floats_without_gradients():
    class MetricModel(DummyModel):
        def compute_metrics(self, batch, outputs):
            assert not torch.is_grad_enabled()
            return {"tensor": outputs.mean(), "count": 3, "flag": True}

    model = MetricModel({"device": "cpu", "dtype": "float32"})

    metrics = model.training_step(torch.ones(1, 2))["metrics"]

    assert set(metrics) == {"tensor", "count", "flag"}
    assert all(type(value) is float for value in metrics.values())
    assert metrics["count"] == 3.0 and metrics["flag"] == 1.0


@pytest.mark.parametrize("bad", [{"vector": torch.ones(2)}, {"text": "x"}, [("a", 1.0)]])
def test_compute_metrics_rejects_non_scalar_values(bad):
    class BadModel(DummyModel):
        def compute_metrics(self, batch, outputs):
            return bad

    model = BadModel({"device": "cpu", "dtype": "float32"})

    with pytest.raises(TypeError):
        model.training_step(torch.ones(1, 2))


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


def test_recap_value_critic_is_registered():
    assert ModelRegistry.get("recap_value_critic") is RECAPValueCritic
