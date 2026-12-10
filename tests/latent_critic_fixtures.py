"""Tiny latent critic configs and batches shared by the critic and evaluation tests."""

from __future__ import annotations

import json

import torch

from open_badger.models import ModelRegistry

CAMERAS, TOKENS, EMBED, HORIZON, HISTORY = 2, 4, 16, 3, 2

def make_config(tmp_path, use_actions=True, **predictive):
    stats = tmp_path / "split.json"
    stats.write_text(json.dumps({"stats": {
        "observation.state": {"q01": [0.0, -1.0, 5.0], "q99": [2.0, 1.0, 5.0]},
        "action": {"q01": [0.0, 0.0], "q99": [1.0, 1.0]},
    }}))
    return {
        "model": {"name": "latent_critic"},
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

def factorized_config(tmp_path, *, failure_penalty=1200.0, outcome_weight=1.0, **predictive):
    config = make_config(tmp_path, **predictive)
    config["model"]["name"] = "factorized_latent_critic"
    config["value"].update(
        max_episode_length=1050, failure_penalty=failure_penalty, outcome_weight=outcome_weight
    )
    return config

def make_critic(tmp_path, **options):
    torch.manual_seed(0)
    return ModelRegistry.build_from_config(factorized_config(tmp_path, **options))
