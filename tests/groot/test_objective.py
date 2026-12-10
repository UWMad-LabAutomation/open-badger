from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from open_badger.groot.objective import MODES, ObjectiveConfig, branch_errors, combine

BATCH, HORIZON, ACTION, STATE, EMBED, FEATURES = 6, 4, 5, 7, 12, 10


class Encoder(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x, ids):
        return self.linear(x)


class TimeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(ACTION + 1, EMBED)

    def forward(self, actions, t, ids):
        return self.linear(torch.cat([actions, (t / 1000.0)[:, None, None].expand(-1, actions.shape[1], 1)], -1))


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(EMBED, EMBED)
        self.cross = nn.Linear(FEATURES, EMBED)
        self.drop = nn.Dropout(0.3)

    def forward(self, hidden_states, encoder_hidden_states, encoder_attention_mask, timestep, return_all_hidden_states):
        pooled = (encoder_hidden_states * encoder_attention_mask[..., None]).mean(1)
        return self.drop(self.mix(hidden_states)) + self.cross(pooled)[:, None, :]


class StandInHead(nn.Module):
    """Same interface and random-number usage as the official FlowmatchingActionHead, with small stand-in layers."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(expand_batch=None, add_pos_embed=True, noise_s=0.999)
        self.num_timestep_buckets = 1000
        self.beta_dist = Beta(1.5, 1.0)
        self.state_encoder = Encoder(STATE, EMBED)
        self.action_encoder = TimeEncoder()
        self.action_decoder = Encoder(EMBED, ACTION)
        self.future_tokens = nn.Embedding(3, EMBED)
        self.position_embedding = nn.Embedding(HORIZON, EMBED)
        self.vlln = nn.LayerNorm(FEATURES)
        self.attention = nn.Dropout(0.3)
        self.model = Core()

    def set_frozen_modules_to_eval_mode(self):
        pass

    def sample_time(self, batch_size, device, dtype):
        return (self.config.noise_s - self.beta_dist.sample([batch_size]).to(device, dtype=dtype)) / self.config.noise_s

    def process_backbone_output(self, output):
        output["backbone_features"] = self.attention(self.vlln(output["backbone_features"]))
        return output


def official_loss(head, backbone, action_input):
    """``FlowmatchingActionHead.forward`` of robocasa-benchmark/Isaac-GR00T, operation by operation."""
    out = head.process_backbone_output(dict(backbone))
    actions = action_input["action"]
    state_features = head.state_encoder(action_input["state"], action_input["embodiment_id"])
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
    t = head.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
    t = t[:, None, None]
    noisy_trajectory = (1 - t) * noise + t * actions
    velocity = actions - noise
    t_discretized = (t[:, 0, 0] * head.num_timestep_buckets).long()
    action_features = head.action_encoder(noisy_trajectory, t_discretized, action_input["embodiment_id"])
    pos_embs = head.position_embedding(torch.arange(action_features.shape[1])).unsqueeze(0)
    action_features = action_features + pos_embs
    future = head.future_tokens.weight.unsqueeze(0).expand(out["backbone_features"].shape[0], -1, -1)
    sa_embs = torch.cat((state_features, future, action_features), dim=1)
    model_output = head.model(
        hidden_states=sa_embs, encoder_hidden_states=out["backbone_features"],
        encoder_attention_mask=out["backbone_attention_mask"], timestep=t_discretized, return_all_hidden_states=False,
    )
    pred = head.action_decoder(model_output, action_input["embodiment_id"])
    pred_actions = pred[:, -actions.shape[1]:]
    action_mask = action_input["action_mask"]
    loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
    return loss.sum() / action_mask.sum()


def inputs(seed=0, padded=True):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(BATCH, HORIZON, ACTION, dtype=torch.bool)
    if padded:
        mask[1, 2:] = False
        mask[3, :, 3:] = False
    action_input = {
        "state": torch.randn(BATCH, 1, STATE, generator=g), "action": torch.randn(BATCH, HORIZON, ACTION, generator=g),
        "action_mask": mask, "embodiment_id": torch.zeros(BATCH, dtype=torch.long),
    }
    backbone = {"backbone_features": torch.randn(BATCH, 9, FEATURES, generator=g), "backbone_attention_mask": torch.ones(BATCH, 9)}
    other = {"backbone_features": torch.randn(BATCH, 9, FEATURES, generator=g), "backbone_attention_mask": torch.ones(BATCH, 9)}
    return action_input, backbone, other


@pytest.fixture
def head():
    torch.manual_seed(0)
    return StandInHead().train()


def run(head, config, action_input, branches, weight=None, seed=3):
    torch.manual_seed(seed)
    errors = branch_errors(head, branches, action_input)
    mask_total = action_input["action_mask"].sum()
    return combine(config, errors[0], mask_total, errors[1] if len(errors) > 1 else None, weight)


def test_sl_loss_equals_the_official_loss_with_the_same_random_draws(head):
    action_input, backbone, _ = inputs()
    torch.manual_seed(3)
    expected = official_loss(head, backbone, action_input)
    loss, terms = run(head, ObjectiveConfig("sl"), action_input, [backbone])
    assert torch.allclose(loss, expected)
    assert set(terms) == {"fm_unconditional"}


def test_loss_is_normalized_by_the_total_valid_mask_not_per_sample(head):
    action_input, backbone, _ = inputs()
    torch.manual_seed(3)
    errors = branch_errors(head, [backbone], action_input)[0]
    expected = errors.sum() / action_input["action_mask"].sum()
    loss, _ = run(head, ObjectiveConfig("sl"), action_input, [backbone])
    assert torch.allclose(loss, expected)
    assert action_input["action_mask"].sum() < action_input["action_mask"].numel()


def test_masked_actions_do_not_contribute(head):
    action_input, backbone, _ = inputs()
    action_input["action_mask"][:] = False
    action_input["action_mask"][0] = True
    torch.manual_seed(3)
    errors = branch_errors(head, [backbone], action_input)[0]
    assert (errors[1:] == 0).all() and errors[0] > 0


def test_recap_is_unconditional_plus_alpha_times_conditioned_with_shared_noise(head):
    action_input, backbone, other = inputs()
    head.eval()
    unconditional, _ = run(head, ObjectiveConfig("sl"), action_input, [backbone])
    conditioned, _ = run(head, ObjectiveConfig("sl"), action_input, [other])
    loss, terms = run(head, ObjectiveConfig("recap", alpha=0.5), action_input, [backbone, other])
    assert torch.allclose(loss, unconditional + 0.5 * conditioned, atol=1e-6)
    assert torch.allclose(terms["fm_unconditional"], unconditional.detach(), atol=1e-6)
    assert torch.allclose(terms["fm_conditioned"], conditioned.detach(), atol=1e-6)


def test_recap_plus_weights_only_the_conditioned_term(head):
    action_input, backbone, other = inputs()
    head.eval()
    weight = torch.tensor([0.25, 1.0, 0.25, 1.0, 1.0, 0.25])
    torch.manual_seed(3)
    errors = branch_errors(head, [backbone, other], action_input)
    loss, terms = run(head, ObjectiveConfig("recap_plus", alpha=2.0), action_input, [backbone, other], weight)
    mask_total = action_input["action_mask"].sum()
    expected = errors[0].sum() / mask_total + 2.0 * (weight * errors[1]).sum() / mask_total
    assert torch.allclose(loss, expected, atol=1e-6)
    recap, recap_terms = run(head, ObjectiveConfig("recap", alpha=2.0), action_input, [backbone, other])
    assert torch.allclose(terms["fm_unconditional"], recap_terms["fm_unconditional"], atol=1e-6)
    assert torch.allclose(terms["fm_conditioned"], recap_terms["fm_conditioned"], atol=1e-6)
    assert loss < recap


def test_recap_plus_with_unit_weights_is_recap(head):
    action_input, backbone, other = inputs()
    head.eval()
    plus, _ = run(head, ObjectiveConfig("recap_plus", alpha=0.7), action_input, [backbone, other], torch.ones(BATCH))
    recap, _ = run(head, ObjectiveConfig("recap", alpha=0.7), action_input, [backbone, other])
    assert torch.allclose(plus, recap)


def test_recap_ignores_the_weights(head):
    action_input, backbone, other = inputs()
    head.eval()
    with_weights, _ = run(head, ObjectiveConfig("recap"), action_input, [backbone, other], torch.full((BATCH,), 0.25))
    without, _ = run(head, ObjectiveConfig("recap"), action_input, [backbone, other])
    assert torch.allclose(with_weights, without)


def test_gradients_flow_to_the_action_head_from_both_branches(head):
    action_input, backbone, other = inputs()
    loss, _ = run(head, ObjectiveConfig("recap_plus"), action_input, [backbone, other], torch.ones(BATCH))
    loss.backward()
    assert all(p.grad is not None for p in head.model.parameters())


def test_sampled_time_follows_the_official_beta_schedule(head):
    t = head.sample_time(20000, "cpu", torch.float32)
    assert -0.0011 <= t.min() and t.max() <= 1.0
    assert abs(t.mean().item() - (0.999 - 0.6) / 0.999) < 0.01


def test_conditioned_modes_need_their_inputs(head):
    action_input, backbone, _ = inputs()
    with pytest.raises(ValueError, match="conditioned branch"):
        run(head, ObjectiveConfig("recap"), action_input, [backbone])
    errors = branch_errors(head, [backbone, backbone], action_input)
    with pytest.raises(ValueError, match="weights"):
        combine(ObjectiveConfig("recap_plus"), errors[0], action_input["action_mask"].sum(), errors[1], None)


def test_config_validation():
    assert MODES == ("sl", "recap", "recap_plus")
    with pytest.raises(ValueError, match="Unknown objective"):
        ObjectiveConfig("rl")
    with pytest.raises(ValueError, match="alpha"):
        ObjectiveConfig("recap", alpha=-1.0)
    assert not ObjectiveConfig("sl").conditioned and ObjectiveConfig("recap_plus").conditioned


def test_the_official_action_head_gives_the_same_sl_loss():
    pytest.importorskip("diffusers")
    pytest.importorskip("gr00t.model.action_head.flow_matching_action_head")
    from groot_fixtures import action_inputs, tiny_official_head
    from transformers.feature_extraction_utils import BatchFeature

    torch.manual_seed(0)
    official = tiny_official_head().train()
    batch = BatchFeature(data=action_inputs(BATCH))
    features = {"backbone_features": torch.randn(BATCH, 9, 24), "backbone_attention_mask": torch.ones(BATCH, 9, dtype=torch.long)}
    torch.manual_seed(5)
    expected = official(BatchFeature(data=dict(features)), batch)["loss"]
    torch.manual_seed(5)
    errors = branch_errors(official, [features], batch)
    assert torch.allclose(errors[0].sum() / batch["action_mask"].sum(), expected)
