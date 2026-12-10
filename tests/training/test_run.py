from pathlib import Path

import pytest
import torch

from open_badger.config import load_training_config
from open_badger.training.datasets import apply_gradient_checkpointing_override
from open_badger.training.run import (
    build_parser,
    file_validation_metrics,
    run_vla_inference_smoke_test,
    run_vla_smoke_test,
)


class ToyVLA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def training_step(self, batch):
        return {
            "loss": self.weight * batch["loss"],
            "metrics": {"metric": 2.0},
        }

    def predict_action_chunk_from_batch(self, batch):
        return batch["actions"]


def test_vla_smoke_test_uses_generic_training_step(capsys):
    model = ToyVLA()

    run_vla_smoke_test(model, [{"loss": torch.tensor(1.0)}])

    assert "VLA forward/loss smoke test passed" in capsys.readouterr().out


def test_vla_inference_smoke_test_accepts_action_chunks(capsys):
    model = ToyVLA()
    actions = torch.zeros(1, 10, 6)

    run_vla_inference_smoke_test(model, [{"actions": actions}])

    assert "VLA inference smoke test passed" in capsys.readouterr().out


def test_vla_inference_smoke_test_requires_model_prediction_hook():
    with pytest.raises(TypeError, match="implement predict_action_chunk_from_batch"):
        run_vla_inference_smoke_test(torch.nn.Linear(1, 1), [{"input": torch.ones(1)}])


def test_vla_inference_smoke_test_rejects_non_finite_action_values():
    model = ToyVLA()
    actions = torch.full((1, 1, 1), float("nan"))

    with pytest.raises(FloatingPointError, match="VLA produced non-finite"):
        run_vla_inference_smoke_test(model, [{"actions": actions}])


def test_validation_metrics_are_filed_so_the_headline_losses_stand_alone():
    metrics = {
        "train/loss": 1.0,
        "val/loss": 2.0, "val/loss_total": 3.0, "val/loss_q": 4.0, "val/loss_pred": 5.0,
        "val/expected_return_mae": 6.0, "val/loss_pred_weighted": 7.0,
        "val/OpenDrawer/success/loss_q": 8.0,
    }
    assert file_validation_metrics(metrics) == {
        "train/loss": 1.0,
        "val_metrics/loss": 2.0, "val/loss_total": 3.0, "val/loss_q": 4.0, "val/loss_pred": 5.0,
        "val_metrics/expected_return_mae": 6.0, "val_metrics/loss_pred_weighted": 7.0,
        "val_groups/OpenDrawer/success/loss_q": 8.0,
    }
    plain = {"val/loss": 2.0, "val/accuracy": 0.5, "val/success/loss": 1.0}
    assert file_validation_metrics(plain) == plain

def test_gradient_checkpointing_cli_override_targets_selected_strategy():
    model_config, _ = load_training_config(
        Path(__file__).resolve().parents[2] / "configs/training/vla/molmoact2.yaml",
        strategy="lora",
    )

    apply_gradient_checkpointing_override(model_config, True)

    assert model_config["finetuning"]["strategies"]["lora"]["gradient_checkpointing"] is True
    assert model_config["finetuning"]["strategies"]["full_finetune"]["gradient_checkpointing"] is True

def test_gradient_checkpointing_cli_flag_supports_on_and_off():
    parser = build_parser()

    assert parser.parse_args(["--gradient-checkpointing"]).gradient_checkpointing is True
    assert parser.parse_args(["--no-gradient-checkpointing"]).gradient_checkpointing is False

def test_max_updates_resolution_prefers_steps_then_epochs_then_config():
    from types import SimpleNamespace

    from open_badger.training.run import resolve_max_updates

    def resolve(max_updates=None, epochs=None, config=None, batches=1135, accumulation=1):
        args = SimpleNamespace(max_updates=max_updates, epochs=epochs)
        return resolve_max_updates(
            args, config or {}, batches_per_epoch=batches, gradient_accumulation_steps=accumulation
        )

    assert resolve(max_updates=50, epochs=4, config={"epochs": 9}) == 50       # explicit steps win
    assert resolve(epochs=4) == 4540                                          # CLI epochs
    assert resolve(config={"epochs": 4, "max_steps": 7}) == 4540              # config epochs
    assert resolve(config={"epochs": None, "max_steps": 7}) == 7              # steps fallback
    assert resolve(epochs=0.5) == 568                                         # ceil(567.5)
    assert resolve(epochs=2, batches=10, accumulation=4) == 5                 # 20 batches / 4
    with pytest.raises(ValueError, match="positive"):
        resolve(epochs=0)
    with pytest.raises(ValueError, match="positive"):
        resolve(max_updates=0)
    with pytest.raises(ValueError, match="Set --max-updates"):
        resolve(config={"epochs": None, "max_steps": None})
