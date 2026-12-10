import pytest
import torch
from torch import nn

pytest.importorskip("diffusers")
pytest.importorskip("gr00t.model.gr00t_n1")

from groot_fixtures import ACTION, FEATURES, HORIZON, action_inputs, tiny_official_head  # noqa: E402
from transformers.feature_extraction_utils import BatchFeature  # noqa: E402

from open_badger.groot.model import ObjectiveGR00T, check_trainable, parameter_report  # noqa: E402
from open_badger.groot.objective import ObjectiveConfig  # noqa: E402

BATCH = 4


class StubBackbone(nn.Module):
    """Frozen embedding of the prompt tokens in place of the Eagle backbone."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(50, FEATURES)
        self.embedding.requires_grad_(False)

    def prepare_input(self, batch):
        return BatchFeature(data=batch)

    def forward(self, inputs):
        return BatchFeature(data={"backbone_features": self.embedding(inputs["eagle_input_ids"]), "backbone_attention_mask": inputs["eagle_attention_mask"]})


def build(mode, alpha=1.0):
    torch.manual_seed(0)
    model = ObjectiveGR00T.__new__(ObjectiveGR00T)
    nn.Module.__init__(model)
    model.backbone, model.action_head = StubBackbone(), tiny_official_head()
    model.action_horizon, model.action_dim = HORIZON, ACTION
    model.set_objective(ObjectiveConfig(mode, alpha))
    return model.train()


def batch(label=(1, 0, 1, 0), weight=(0.25, 1.0, 0.25, 1.0)):
    ids = torch.randint(0, 50, (BATCH, 6))
    return {
        **action_inputs(BATCH), "eagle_input_ids": ids, "eagle_attention_mask": torch.ones(BATCH, 6, dtype=torch.long),
        "cond_eagle_input_ids": torch.cat([ids, torch.randint(0, 50, (BATCH, 3))], 1), "cond_eagle_attention_mask": torch.ones(BATCH, 9, dtype=torch.long),
        "advantage_label": torch.tensor(label), "chunk_weight": torch.tensor(weight),
    }


def test_trainable_parameters_are_the_whole_action_head_and_none_of_the_backbone():
    model = build("sl")
    check_trainable(model)
    report = parameter_report(model, depth=2)
    assert report["frozen"] == model.backbone.embedding.weight.numel()
    assert report["trainable"] == sum(p.numel() for p in model.action_head.parameters())
    assert report["total"] == report["trainable"] + report["frozen"]
    model.action_head.model.requires_grad_(False)
    with pytest.raises(RuntimeError, match="requires_grad"):
        check_trainable(model)


def test_every_mode_returns_a_scalar_loss_and_trains_only_the_action_head():
    inputs = batch()
    for mode in ("sl", "recap", "recap_plus"):
        model = build(mode)
        loss = model(inputs)["loss"]
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None for p in model.action_head.parameters())
        assert model.backbone.embedding.weight.grad is None


def test_recap_modes_log_their_terms_and_sl_ignores_the_indicator_inputs():
    model = build("recap_plus")
    model(batch())
    metrics = model.pop_metrics()
    assert {"objective/fm_unconditional", "objective/fm_conditioned", "objective/fm_conditioned_weighted", "objective/positive_fraction"} <= set(metrics)
    assert metrics["objective/positive_fraction"] == 0.5 and metrics["objective/mean_weight"] == pytest.approx(0.625)
    assert model.pop_metrics() == {}
    assert set(build("sl").pop_metrics()) == set()
    sl = build("sl")
    sl(batch())
    assert set(sl.pop_metrics()) == {"objective/fm_unconditional"}


def test_recap_plus_down_weights_only_the_conditioned_term_of_the_same_batch():
    inputs = batch()
    losses = {}
    for mode in ("recap", "recap_plus"):
        model = build(mode)
        torch.manual_seed(1)
        losses[mode] = model(inputs)["loss"].item()
    terms = build("recap_plus")
    torch.manual_seed(1)
    terms(inputs)
    metrics = terms.pop_metrics()
    assert losses["recap_plus"] < losses["recap"]
    assert losses["recap"] - losses["recap_plus"] == pytest.approx(metrics["objective/fm_conditioned"] - metrics["objective/fm_conditioned_weighted"], abs=1e-4)


def test_conditioned_modes_require_the_indicator_inputs():
    inputs = {k: v for k, v in batch().items() if not k.startswith("cond_")}
    with pytest.raises(ValueError, match="cond_eagle"):
        build("recap")(inputs)
