"""A tiny official GR00T action head and matching inputs (needs the official stack: diffusers and the pinned transformers)."""

import torch

ACTION, HORIZON, STATE, FEATURES = 5, 4, 7, 24


def tiny_official_head():
    flow = __import__("gr00t.model.action_head.flow_matching_action_head", fromlist=["x"])
    config = flow.FlowmatchingActionHeadConfig(
        action_dim=ACTION, action_horizon=HORIZON, input_embedding_dim=32, backbone_embedding_dim=FEATURES, hidden_size=16,
        max_state_dim=STATE, max_seq_len=64, num_inference_timesteps=2,
        diffusion_model_cfg={"num_attention_heads": 2, "attention_head_dim": 16, "output_dim": 16, "num_layers": 2, "dropout": 0.2,
                             "final_dropout": True, "interleave_self_attention": True, "norm_type": "ada_norm",
                             "positional_embeddings": None, "cross_attention_dim": FEATURES},
        vl_self_attention_cfg={"num_attention_heads": 2, "attention_head_dim": 12, "dropout": 0.2, "final_dropout": True,
                               "num_layers": 1, "positional_embeddings": None},
    )
    return flow.FlowmatchingActionHead(config)


def action_inputs(batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(batch, HORIZON, ACTION, dtype=torch.bool)
    mask[1, 2:] = False
    return {
        "state": torch.randn(batch, 1, STATE, generator=g), "action": torch.randn(batch, HORIZON, ACTION, generator=g),
        "action_mask": mask, "embodiment_id": torch.zeros(batch, dtype=torch.long),
    }
