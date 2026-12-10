import random
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from open_badger.config import load_training_config
from open_badger.data import open_lerobot_dataset
from open_badger.training.checkpointing import TrainingCheckpointManager
from open_badger.training.datasets import apply_gradient_checkpointing_override
from open_badger.training.loop import (
    build_optimizer,
    build_training_dataloader,
    evaluate,
    seed_training,
    train,
)
from open_badger.training.run import build_parser, file_validation_metrics


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.device = torch.device("cpu")

    def training_step(self, batch):
        loss = (self.weight * batch["input"] - batch["target"]).square().mean()
        return {"loss": loss, "metrics": {"train_loss": loss.detach()}}


class IndexDataset(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {
            "index": torch.tensor(index),
            "input": torch.tensor(1.0),
            "target": torch.tensor(float(index)),
        }


class RecordingIndexModel(ToyModel):
    def __init__(self):
        super().__init__()
        self.seen_indices = []

    def training_step(self, batch):
        self.seen_indices.extend(batch["index"].tolist())
        return super().training_step(batch)


def test_train_runs_optimizer_steps_with_gradient_accumulation():
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [
        {"input": torch.tensor([1.0]), "target": torch.tensor([1.0])},
        {"input": torch.tensor([2.0]), "target": torch.tensor([2.0])},
    ]

    result = train(
        model,
        batches,
        optimizer,
        max_steps=2,
        gradient_accumulation_steps=2,
    )

    assert result.steps == 2
    assert result.loss >= 0
    assert result.metrics["train_loss"] >= 0
    assert model.weight.item() > 0


def test_seed_training_repeats_python_and_torch_randomness():
    seed_training(42)
    expected = (torch.rand(1), random.random())

    seed_training(42)
    actual = (torch.rand(1), random.random())

    assert torch.equal(expected[0], actual[0])
    assert expected[1] == actual[1]


def test_train_logs_metrics_on_interval_and_final_step():
    class RecordingLogger:
        def __init__(self):
            self.events = []

        def log_metrics(self, metrics, *, step):
            self.events.append((step, dict(metrics)))

        def close(self):
            pass

    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    logger = RecordingLogger()

    train(
        model,
        [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}],
        optimizer,
        max_steps=3,
        log_every_steps=2,
        metric_logger=logger,
    )

    assert [step for step, _ in logger.events] == [2, 3]
    assert all("train/loss" in metrics for _, metrics in logger.events)
    assert all("train/update_time_seconds" in metrics for _, metrics in logger.events)
    assert all(0 <= metrics["train/data_wait_seconds"] <= metrics["train/update_time_seconds"]
               for _, metrics in logger.events)
    assert all("train/train_loss" in metrics for _, metrics in logger.events)


def test_train_resumes_from_checkpoint_and_saves_final_update(tmp_path):
    model = ToyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    manager = TrainingCheckpointManager(
        tmp_path / "run",
        keep_last_n=2,
        identity={"strategy": "lora", "dataset_id": "demo/data"},
    )
    batches = [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}]
    train(
        model,
        batches,
        optimizer,
        max_steps=2,
        checkpoint_every_steps=2,
        checkpoint_callback=lambda step: manager.save(model, optimizer, step=step),
    )

    resumed_model = ToyModel()
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=0.1)
    start_step = manager.load("latest", resumed_model, resumed_optimizer)
    assert start_step == 2
    assert resumed_model.weight.item() == pytest.approx(model.weight.item())
    assert resumed_optimizer.state_dict()["state"]

    result = train(
        resumed_model,
        batches,
        resumed_optimizer,
        max_steps=3,
        start_step=start_step,
        checkpoint_every_steps=2,
        checkpoint_callback=lambda step: manager.save(
            resumed_model, resumed_optimizer, step=step
        ),
    )

    assert result.steps == 3
    assert (tmp_path / "run" / "checkpoint-00000003" / "model.safetensors").is_file()


def test_resumed_training_continues_at_saved_batch_offset():
    class RecordingModel(ToyModel):
        def __init__(self):
            super().__init__()
            self.seen_targets = []

        def training_step(self, batch):
            self.seen_targets.append(float(batch["target"].item()))
            return super().training_step(batch)

    model = RecordingModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [
        {"input": torch.tensor([1.0]), "target": torch.tensor([1.0])},
        {"input": torch.tensor([2.0]), "target": torch.tensor([2.0])},
    ]

    train(model, batches, optimizer, max_steps=2, start_step=1)

    assert model.seen_targets == [2.0]


def test_train_saves_checkpoint_on_final_update_before_interval():
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    saved_steps = []

    train(
        model,
        [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}],
        optimizer,
        max_steps=1,
        checkpoint_every_steps=1000,
        checkpoint_callback=saved_steps.append,
    )

    assert saved_steps == [1]


def test_train_rejects_empty_batches():
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    try:
        train(model, [], optimizer, max_steps=1)
    except ValueError as exc:
        assert "empty batch iterable" in str(exc)
    else:
        raise AssertionError("Expected an empty iterable to be rejected.")


def loader_config(**loader):
    return {"loader": {"batch_size": 3, "num_workers": 0, **loader}}


def test_build_training_dataloader_uses_standard_loader_settings():
    loader = build_training_dataloader(
        IndexDataset(10),
        loader_config(batch_size=4, num_workers=2, persistent_workers=True, drop_last=True),
        seed=1,
    )

    assert isinstance(loader, DataLoader)
    assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
    assert loader.sampler.generator.initial_seed() == 1
    assert loader.batch_size == 4
    assert loader.num_workers == 2
    assert loader.persistent_workers is True
    assert len(loader) == 2


def test_build_training_dataloader_rejects_invalid_settings():
    with pytest.raises(ValueError, match="persistent_workers"):
        build_training_dataloader(IndexDataset(2), loader_config(persistent_workers=True))
    with pytest.raises(ValueError, match="batch_size"):
        build_training_dataloader(IndexDataset(2), loader_config(batch_size=0))
    with pytest.raises(ValueError, match="empty dataset"):
        build_training_dataloader(IndexDataset(0), loader_config())


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("start_step", [1, 3, 4, 6])
def test_resume_continues_exact_sample_order_across_epochs(shuffle, start_step):
    # 10 samples, batch size 3 -> 4 batches per epoch; 2 accumulation steps per update.
    config = loader_config(shuffle=shuffle)
    full = RecordingIndexModel()
    train(
        full,
        build_training_dataloader(IndexDataset(10), config, seed=7),
        torch.optim.SGD(full.parameters(), lr=0.0),
        max_steps=8,
        gradient_accumulation_steps=2,
        shuffle_seed=7,
    )

    resumed = RecordingIndexModel()
    train(
        resumed,
        build_training_dataloader(IndexDataset(10), config, seed=7),
        torch.optim.SGD(resumed.parameters(), lr=0.0),
        max_steps=8,
        gradient_accumulation_steps=2,
        start_step=start_step,
        shuffle_seed=7,
    )

    first_epoch = full.seen_indices[:10]
    assert sorted(first_epoch) == list(range(10))
    assert (first_epoch != list(range(10))) is shuffle
    assert full.seen_indices[10:20] != first_epoch or not shuffle
    skipped_samples = sum(
        len(batch) for batch in _batches_of(full.seen_indices, 10, 3)[: start_step * 2]
    )
    assert resumed.seen_indices == full.seen_indices[skipped_samples:]


def _batches_of(indices, epoch_size, batch_size):
    batches = []
    for start in range(0, len(indices), epoch_size):
        epoch = indices[start : start + epoch_size]
        batches.extend(epoch[i : i + batch_size] for i in range(0, len(epoch), batch_size))
    return batches


def test_resume_rejects_unseeded_shuffled_loaders():
    loader = DataLoader(IndexDataset(4), batch_size=1, shuffle=True)
    model = ToyModel()

    with pytest.raises(ValueError, match="Exact mid-epoch resume"):
        train(
            model,
            loader,
            torch.optim.SGD(model.parameters(), lr=0.1),
            max_steps=3,
            start_step=1,
        )


def test_train_passes_native_action_chunks_and_masks_to_model(synthetic_data_config):
    class ChunkModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.device = torch.device("cpu")
            self.batches = []

        def training_step(self, batch):
            self.batches.append(batch)
            valid = (~batch["action_is_pad"]).unsqueeze(-1)
            loss = ((batch["action"] * self.scale).square() * valid).mean()
            return {"loss": loss}

    class RecordingLogger:
        def __init__(self):
            self.events = []

        def log_metrics(self, metrics, *, step):
            self.events.append((step, dict(metrics)))

        def close(self):
            pass

    dataset = open_lerobot_dataset(synthetic_data_config(action_horizon=4))
    model = ChunkModel()
    logger = RecordingLogger()
    result = train(
        model,
        build_training_dataloader(dataset, loader_config(batch_size=2), seed=0),
        torch.optim.SGD(model.parameters(), lr=1.0e-7),
        max_steps=len(dataset),
        log_every_steps=1,
        metric_logger=logger,
    )

    assert result.steps == len(dataset)
    assert model.batches[0]["action"].shape == (2, 4, 2)
    assert model.batches[0]["action_is_pad"].shape == (2, 4)
    assert any(batch["action_is_pad"].any() for batch in model.batches)
    assert logger.events[0][0] == 1
    assert "train/loss" in logger.events[0][1]


def test_load_training_config_composes_referenced_model_and_data_configs():
    repository_root = Path(__file__).resolve().parents[2]

    model_config, data_config = load_training_config(
        repository_root / "configs/training/train.yaml"
    )

    assert model_config["model"]["name"] == "molmoact2"
    assert model_config["finetuning"]["selected_strategy"] == "lora"
    assert model_config["data"]["sampling"]["action_horizon"] == 10
    assert model_config["training"]["logging"]["every_steps"] == 10
    assert model_config["training"]["logging"]["tensorboard"]["enabled"] is False
    assert data_config["loader"]["shuffle"] is True
    assert "manifest" not in data_config


def test_load_training_config_supports_strategy_override():
    repository_root = Path(__file__).resolve().parents[2]

    model_config, _ = load_training_config(
        repository_root / "configs/training/train.yaml",
        strategy="full_finetune",
    )

    assert model_config["finetuning"]["selected_strategy"] == "full_finetune"
    assert model_config["finetuning"]["action_expert_only"] is False


def test_model_variant_and_overrides_compose_one_model_file(tmp_path):
    (tmp_path / "model.yaml").write_text(
        "runtime: {device: cuda:0}\n"
        "finetuning: {optimizer: {eps: 1.0e-6}}\n"
        "variants:\n"
        "  small: {model: {name: small}, input: {size: [8, 8], names: [a, b]}, "
        "finetuning: {strategies: {full: {}}}}\n"
        "  large: {model: {name: large}, finetuning: {strategies: {full: {}}}}\n"
    )
    (tmp_path / "data.yaml").write_text("loader: {}\n")

    def job(model_lines):
        path = tmp_path / "job.yaml"
        path.write_text("model:\n  config: model.yaml\n  strategy: full\n" + model_lines + "data:\n  config: data.yaml\n")
        return path

    config, _ = load_training_config(job("  variant: small\n  overrides:\n    input: {names: [c]}\n"))
    assert config["model"]["name"] == "small" and config["runtime"]["device"] == "cuda:0"
    assert config["input"] == {"size": [8, 8], "names": ["c"]}
    assert config["finetuning"]["optimizer"]["eps"] == 1.0e-6
    assert "variants" not in config

    with pytest.raises(ValueError, match="one of: large, small"):
        load_training_config(job(""))
    with pytest.raises(ValueError, match="one of: large, small"):
        load_training_config(job("  variant: medium\n"))


def test_model_variant_requires_a_file_with_variants(tmp_path):
    (tmp_path / "model.yaml").write_text("finetuning: {strategies: {full: {}}}\n")
    (tmp_path / "data.yaml").write_text("loader: {}\n")
    (tmp_path / "job.yaml").write_text(
        "model: {config: model.yaml, strategy: full, variant: small}\ndata: {config: data.yaml}\n"
    )

    with pytest.raises(ValueError, match="defines no variants"):
        load_training_config(tmp_path / "job.yaml")


def test_action_expert_only_is_a_finetuning_strategy():
    repository_root = Path(__file__).resolve().parents[2]

    model_config, _ = load_training_config(
        repository_root / "configs/training/train.yaml",
        strategy="action_expert_only",
    )

    assert model_config["finetuning"]["selected_strategy"] == "action_expert_only"
    assert model_config["finetuning"]["strategies"]["action_expert_only"][
        "train_mode_vlm"
    ] == "freeze"


def test_action_expert_only_is_independent_of_full_finetune_method():
    repository_root = Path(__file__).resolve().parents[2]

    model_config, _ = load_training_config(
        repository_root / "configs/training/train.yaml",
        strategy="full_finetune",
    )

    model_config["finetuning"]["action_expert_only"] = True
    assert model_config["finetuning"]["selected_strategy"] == "full_finetune"
    assert model_config["finetuning"]["action_expert_only"] is True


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
        Path(__file__).resolve().parents[2] / "configs/training/train.yaml",
        strategy="lora",
    )

    apply_gradient_checkpointing_override(model_config, True)

    assert model_config["finetuning"]["strategies"]["lora"]["gradient_checkpointing"] is True
    assert model_config["finetuning"]["strategies"]["full_finetune"]["gradient_checkpointing"] is True


def test_gradient_checkpointing_cli_flag_supports_on_and_off():
    parser = build_parser()

    assert parser.parse_args(["--gradient-checkpointing"]).gradient_checkpointing is True
    assert parser.parse_args(["--no-gradient-checkpointing"]).gradient_checkpointing is False


def test_build_optimizer_uses_model_parameter_groups():
    model = ToyModel()
    model.policy = object()
    model.optimizer_parameter_groups = lambda: [{"params": [model.weight], "lr": 0.03}]

    optimizer = build_optimizer(
        model,
        {
            "finetuning": {
                "optimizer": {
                    "learning_rate": 0.1,
                    "betas": [0.8, 0.9],
                    "eps": 1e-6,
                    "weight_decay": 0.01,
                }
            }
        },
    )

    assert optimizer.param_groups[0]["lr"] == 0.03
    assert optimizer.defaults["lr"] == 0.1
    assert optimizer.defaults["betas"] == (0.8, 0.9)


class ScoreModel(ToyModel):
    """Loss is the mean of the batch's ``value``; reports a second metric."""

    def training_step(self, batch):
        loss = batch["value"].float().mean() + 0 * self.weight
        return {"loss": loss, "metrics": {"double": loss.detach() * 2}}


def value_batches(*values_per_batch):
    return [{"value": torch.tensor(values)} for values in values_per_batch]


def test_evaluate_weights_by_samples_per_group_and_pools_across_groups():
    model = ScoreModel()
    groups = {
        "a": value_batches([1.0, 1.0, 1.0], [5.0]),   # mean over 4 samples = 2.0
        "b": value_batches([10.0]),                   # mean over 1 sample = 10.0
    }

    metrics = evaluate(model, groups)

    assert metrics["val/a/loss"] == 2.0 and metrics["val/a/double"] == 4.0
    assert metrics["val/b/loss"] == 10.0
    assert metrics["val/loss"] == (4 * 2.0 + 10.0) / 5
    assert metrics["val/double"] == 2 * metrics["val/loss"]


def test_evaluate_omits_the_group_level_for_a_single_all_group():
    metrics = evaluate(ScoreModel(), {"all": value_batches([2.0])})

    assert set(metrics) == {"val/loss", "val/double"}


def test_evaluate_runs_without_gradients_and_restores_training_mode():
    model = ScoreModel()
    model.train()
    modes = []
    original = model.training_step

    def recording_step(batch):
        modes.append((model.training, torch.is_grad_enabled()))
        return original(batch)

    model.training_step = recording_step

    evaluate(model, {"all": value_batches([1.0])})

    assert modes == [(False, False)] and model.training is True


def test_evaluate_rejects_empty_groups():
    with pytest.raises(ValueError, match="no batches"):
        evaluate(ScoreModel(), {"empty": []})


def test_train_validates_on_schedule_and_logs_validation_metrics():
    class RecordingLogger:
        def __init__(self):
            self.events = []

        def log_metrics(self, metrics, *, step):
            self.events.append((step, dict(metrics)))

        def close(self):
            pass

    model = ToyModel()
    calls = []

    def validate():
        calls.append(model.training)
        return {"val/loss": 0.5}

    logger = RecordingLogger()
    train(
        model,
        [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}],
        torch.optim.SGD(model.parameters(), lr=0.1),
        max_steps=5,
        log_every_steps=100,
        metric_logger=logger,
        validate=validate,
        validate_every_steps=2,
    )

    # Steps 2 and 4, plus the final step 5; training mode is restored after each pass.
    assert [step for step, m in logger.events if "val/loss" in m] == [2, 4, 5]
    assert len(calls) == 3 and model.training is True


def test_train_requires_a_validation_interval():
    with pytest.raises(ValueError, match="validate_every_steps"):
        train(
            ToyModel(), [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}],
            torch.optim.SGD(ToyModel().parameters(), lr=0.1), max_steps=1, validate=lambda: {},
        )


def test_max_updates_resolution_prefers_steps_then_epochs_then_config():
    from types import SimpleNamespace

    from open_badger.training.run import resolve_max_updates

    def resolve(max_steps=None, epochs=None, config=None, batches=1135, accumulation=1):
        args = SimpleNamespace(max_steps=max_steps, epochs=epochs)
        return resolve_max_updates(
            args, config or {}, batches_per_epoch=batches, gradient_accumulation_steps=accumulation
        )

    assert resolve(max_steps=50, epochs=4, config={"epochs": 9}) == 50       # explicit steps win
    assert resolve(epochs=4) == 4540                                          # CLI epochs
    assert resolve(config={"epochs": 4, "max_steps": 7}) == 4540              # config epochs
    assert resolve(config={"epochs": None, "max_steps": 7}) == 7              # steps fallback
    assert resolve(epochs=0.5) == 568                                         # ceil(567.5)
    assert resolve(epochs=2, batches=10, accumulation=4) == 5                 # 20 batches / 4
    with pytest.raises(ValueError, match="positive"):
        resolve(epochs=0)
    with pytest.raises(ValueError, match="positive"):
        resolve(max_steps=0)
    with pytest.raises(ValueError, match="Set --max-updates"):
        resolve(config={"epochs": None, "max_steps": None})


def test_gpu_memory_metric_is_empty_without_cuda_and_reports_gb_with_it(monkeypatch):
    from open_badger.training import loop as training

    assert training._gpu_memory_metrics(None) == {}
    assert training._gpu_memory_metrics(torch.device("cpu")) == {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3_500_000_000)
    assert training._gpu_memory_metrics(torch.device("cuda:0")) == {
        "train/gpu_peak_allocated_gb": 3.5
    }


def test_cosine_schedule_warms_up_decays_and_floors():
    from open_badger.training.loop import build_lr_schedule

    factor = build_lr_schedule(
        {"type": "cosine", "warmup_steps": 100, "decay_steps": None, "decay_learning_rate": 1e-6},
        max_steps=1100, peak_lr=1e-4,
    )

    assert factor(50) == pytest.approx(0.5) and factor(100) == pytest.approx(1.0)   # linear warmup
    assert factor(600) == pytest.approx(0.505, abs=1e-3)                             # cosine midpoint (floor 0.01)
    assert factor(1100) == pytest.approx(0.01) and factor(5000) == pytest.approx(0.01)
    rates = [factor(s) for s in range(100, 1101, 50)]
    assert rates == sorted(rates, reverse=True)                                      # monotone decay


def test_schedule_is_opt_in_and_validates_its_settings():
    from open_badger.training.loop import build_lr_schedule

    assert build_lr_schedule({"warmup_steps": 200}, max_steps=10, peak_lr=1e-4) is None
    assert build_lr_schedule({"type": "constant"}, max_steps=10, peak_lr=1e-4) is None
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        build_lr_schedule({"type": "exponential"}, max_steps=10, peak_lr=1e-4)
    with pytest.raises(ValueError, match="warmup_steps"):
        build_lr_schedule({"type": "cosine", "warmup_steps": -1}, max_steps=10, peak_lr=1e-4)


def test_train_applies_the_schedule_to_every_group_and_logs_the_rates():
    class RecordingLogger:
        def __init__(self):
            self.events = []

        def log_metrics(self, metrics, *, step):
            self.events.append((step, dict(metrics)))

        def close(self):
            pass

    model = ToyModel()
    extra = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([{"params": [model.weight], "lr": 0.1}, {"params": [extra], "lr": 0.02}])
    seen = []
    original = optimizer.step
    optimizer.step = lambda: (seen.append([g["lr"] for g in optimizer.param_groups]), original())[1]
    logger = RecordingLogger()

    train(
        model, [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}], optimizer,
        max_steps=3, log_every_steps=1, metric_logger=logger, lr_schedule=lambda step: step / 4,
    )

    assert seen == [pytest.approx([0.025, 0.005]), pytest.approx([0.05, 0.01]), pytest.approx([0.075, 0.015])]
    assert logger.events[-1][1]["train/lr_group0"] == pytest.approx(0.075)
    assert logger.events[-1][1]["train/lr_group1"] == pytest.approx(0.015)


def test_resumed_runs_scale_the_original_rate_not_the_scheduled_one():
    schedule = lambda step: 1.0 / step  # noqa: E731 - distinctive per-step values
    batch = [{"input": torch.tensor([1.0]), "target": torch.tensor([1.0])}]
    first = ToyModel()
    first_optimizer = torch.optim.SGD(first.parameters(), lr=0.1)
    train(first, batch, first_optimizer, max_steps=2, lr_schedule=schedule)
    saved = first_optimizer.state_dict()                    # lr is now 0.1 / 2 = 0.05

    resumed = ToyModel()
    resumed_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.1)
    resumed_optimizer.load_state_dict(saved)
    seen = []
    original = resumed_optimizer.step
    resumed_optimizer.step = lambda: (seen.append(resumed_optimizer.param_groups[0]["lr"]), original())[1]

    train(resumed, batch, resumed_optimizer, max_steps=3, start_step=2, lr_schedule=schedule)

    assert saved["param_groups"][0]["initial_lr"] == 0.1 and saved["param_groups"][0]["lr"] == 0.05
    assert seen == [pytest.approx(0.1 / 3)]                 # 0.1 * schedule(3), not 0.05 * schedule(3)


def test_train_averages_each_metric_over_the_microbatches_that_report_it():
    class OccasionalMetricModel(ToyModel):
        def training_step(self, batch):
            result = super().training_step(batch)
            if batch["input"].item() == 2.0:
                result["metrics"]["occasional"] = 6.0
            return result

    result = train(
        OccasionalMetricModel(),
        [
            {"input": torch.tensor([1.0]), "target": torch.tensor([1.0])},
            {"input": torch.tensor([2.0]), "target": torch.tensor([2.0])},
        ],
        torch.optim.SGD([torch.nn.Parameter(torch.tensor(0.0))], lr=0.0),
        max_steps=1,
        gradient_accumulation_steps=2,
    )

    assert result.metrics["occasional"] == 6.0


def test_evaluate_pools_selected_groups():
    groups = {
        "a": value_batches([1.0, 1.0]),
        "b": value_batches([4.0]),
        "c": value_batches([10.0]),
    }

    metrics = evaluate(ScoreModel(), groups, pools={"autonomous": ["a", "b"], "human": ["c"]})

    assert metrics["val_autonomous/loss"] == 2.0 and metrics["val_human/loss"] == 10.0
    assert metrics["val_autonomous/double"] == 4.0 and metrics["val/loss"] == 4.0
    with pytest.raises(ValueError, match="unknown"):
        evaluate(ScoreModel(), groups, pools={"x": ["missing"]})
