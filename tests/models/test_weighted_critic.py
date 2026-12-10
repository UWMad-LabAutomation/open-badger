import pytest
import torch
from test_predictive_critic import make_batch, make_config

from open_badger.models import ModelRegistry
from open_badger.training.training import evaluate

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
    from open_badger.training.supervision_weights import phase_ratios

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
