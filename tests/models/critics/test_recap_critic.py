from types import SimpleNamespace

import pytest
import torch

from open_badger.models import RECAPCritic

NUM_BINS = 201


class FakeProcessor:
    """Mimics the Qwen3.5 processor's interface without tokenizer files."""

    def __init__(self):
        self.chat_messages = []
        self.images = None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is False
        self.chat_messages.append(messages)
        content = messages[0]["content"]
        images = "<img>" * sum(item["type"] == "image" for item in content)
        return images + content[-1]["text"]

    def __call__(self, *, text, images, return_tensors, padding):
        self.images = images
        lengths = [len(t) % 5 + 2 for t in text]  # ragged lengths exercise padding
        longest = max(lengths)
        ids = torch.zeros(len(text), longest, dtype=torch.long)
        mask = torch.zeros(len(text), longest, dtype=torch.long)
        for row, length in enumerate(lengths):
            ids[row, :length] = torch.arange(1, length + 1)
            mask[row, :length] = 1
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "pixel_values": torch.ones(len(images), 4),
        }


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 2048)
        self.visual = torch.nn.Linear(4, 2048)

    def forward(self, input_ids, attention_mask=None, pixel_values=None, **kwargs):
        hidden = self.embedding(input_ids) + self.visual(pixel_values).sum()
        return SimpleNamespace(last_hidden_state=hidden)


def make_critic(**overrides):
    model = RECAPCritic.__new__(RECAPCritic)
    torch.nn.Module.__init__(model)
    model.config = {
        "finetuning": {
            "optimizer": {"learning_rate": 1e-5, "vision_learning_rate": 5e-6,
                          "value_head_learning_rate": 5e-5}
        }
    }
    model.backbone = TinyBackbone()
    model.value_head = torch.nn.Linear(2048, NUM_BINS)
    model.value_softmax = torch.nn.Softmax(dim=-1)
    model.num_value_bins = NUM_BINS
    model.device = torch.device("cpu")
    model.dtype = torch.float32
    model.image_keys = ["observation.images.a", "observation.images.b"]
    model.image_size = None
    model.prompt = RECAPCritic.default_prompt
    model.processor = FakeProcessor()
    model.train_mode = "full"
    model.strategy = "full_finetune"
    model.use_state = False
    model.use_actions = False
    model.use_timestep = False
    model.num_levels = 11
    model.action_horizon = 0
    model._quantile_ranges = {}
    for key, value in overrides.items():
        setattr(model, key, value)
    return model


def make_batch(classes=(0, 200)):
    return {
        "observation.images.a": torch.rand(2, 3, 8, 6),
        "observation.images.b": torch.rand(2, 3, 8, 6),
        "task": ["put the cup in the box", "open the drawer"],
        "return_class": torch.tensor(classes),
        "return": torch.tensor([0.0, -1800.0]),
    }


def test_preprocess_formats_cameras_and_task_with_chat_template():
    model = make_critic()

    inputs = model.preprocess_batch(make_batch())

    messages = model.processor.chat_messages[0][0]
    assert messages["role"] == "user"
    assert [item["type"] for item in messages["content"]] == ["image", "image", "text"]
    assert "put the cup in the box" in messages["content"][-1]["text"]
    # Images are flattened example-major, camera-minor, as HWC uint8.
    assert len(model.processor.images) == 4
    assert model.processor.images[0].shape == (8, 6, 3)
    assert model.processor.images[0].dtype == "uint8"
    assert set(inputs) == {"input_ids", "attention_mask", "pixel_values"}
    assert "return_class" not in inputs


def test_preprocess_resizes_cameras_when_configured():
    model = make_critic(image_size=(4, 4))

    model.preprocess_batch(make_batch())

    assert model.processor.images[0].shape == (4, 4, 3)


def test_preprocess_requires_a_task_per_example():
    batch = make_batch()
    batch["task"] = ["only one"]

    with pytest.raises(ValueError, match="task"):
        make_critic().preprocess_batch(batch)


def test_training_step_uses_class_cross_entropy_and_reports_metrics():
    model = make_critic()
    batch = make_batch()

    result = model.training_step(batch)

    logits = result["outputs"]["logits"]
    assert logits.shape == (2, NUM_BINS)
    assert torch.allclose(result["outputs"]["probabilities"].sum(-1), torch.ones(2))
    expected = torch.nn.functional.cross_entropy(logits, batch["return_class"])
    assert torch.allclose(result["loss"], expected)
    assert set(result["metrics"]) == {
        "accuracy", "mean_abs_bin_error", "expected_abs_bin_error"
    }
    result["loss"].backward()
    assert model.value_head.weight.grad is not None
    assert model.backbone.embedding.weight.grad is not None


def test_loss_pools_the_last_unmasked_token():
    model = make_critic()
    hidden = torch.zeros(2, 4, 2048)
    hidden[0, 1] = 1.0  # last valid token of the first example
    hidden[1, 3] = 2.0

    class FixedBackbone(torch.nn.Module):
        def forward(self, **kwargs):
            return SimpleNamespace(last_hidden_state=hidden)

    model.backbone = FixedBackbone()
    model.value_head = torch.nn.Linear(2048, NUM_BINS, bias=False)
    torch.nn.init.constant_(model.value_head.weight, 1.0)

    logits = model({"attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])})["logits"]

    assert logits[0, 0].item() == 2048.0
    assert logits[1, 0].item() == 4096.0


@pytest.mark.parametrize("classes", [(0, 201), (-1, 3), (0.5, 1.0)])
def test_loss_rejects_invalid_classes(classes):
    model = make_critic()
    batch = make_batch()
    batch["return_class"] = torch.tensor(classes)

    with pytest.raises(ValueError, match="return_class"):
        model.training_step(batch)


def test_loss_requires_the_class_target():
    batch = make_batch()
    del batch["return_class"]

    with pytest.raises(KeyError, match="return_class"):
        make_critic().training_step(batch)


def test_optimizer_groups_apply_per_component_learning_rates():
    model = make_critic()

    rates = {
        id(parameter): group["lr"]
        for group in model.optimizer_parameter_groups()
        for parameter in group["params"]
    }

    assert rates[id(model.backbone.embedding.weight)] == 1e-5
    assert rates[id(model.backbone.visual.weight)] == 5e-6
    assert rates[id(model.value_head.weight)] == 5e-5
    assert len(rates) == len(list(model.parameters()))


def test_head_only_strategy_checkpoints_and_restores_only_the_head():
    model = make_critic(train_mode="head", strategy="head_only")
    model.backbone.requires_grad_(False)

    name, tensors = model.training_checkpoint_artifact()

    assert name == "value_head.safetensors"
    assert set(tensors) == {"value_head.weight", "value_head.bias"}
    restored = make_critic(train_mode="head", strategy="head_only")
    restored.backbone.requires_grad_(False)  # build_network freezes the backbone in head mode
    restored.load_training_checkpoint_artifact(name, tensors)
    assert torch.equal(restored.value_head.weight, model.value_head.weight)
    with pytest.raises(ValueError, match="does not match"):
        restored.load_training_checkpoint_artifact("model.safetensors", tensors)
    groups = model.optimizer_parameter_groups()
    assert len(groups) == 1 and groups[0]["lr"] == 5e-5


def stats_metadata():
    return SimpleNamespace(
        stats={
            "observation.state": {"q01": [0.0, 0.0], "q99": [10.0, 20.0]},
            "action": {"q01": [0.0, -1.0], "q99": [10.0, 1.0]},
        }
    )


def make_q_critic(**overrides):
    settings = {"use_state": True, "use_actions": True, "action_horizon": 3, **overrides}
    model = make_critic(**settings)
    model.configure_dataset(stats_metadata())
    return model


def make_q_batch():
    batch = make_batch()
    batch["observation.state"] = torch.tensor([[0.0, 10.0], [10.0, 40.0]])
    batch["action"] = torch.tensor(
        [
            [[0.0, -1.0], [5.0, 0.0], [10.0, 1.0]],
            [[2.0, 0.0], [-30.0, 9.0], [99.0, 0.5]],
        ]
    )
    batch["action_is_pad"] = torch.tensor([[False, False, False], [False, True, True]])
    return batch


def prompts(model):
    return [m[0]["content"][-1]["text"] for m in model.processor.chat_messages]


def test_state_and_actions_are_quantized_into_the_prompt_text():
    model = make_q_critic()

    model.preprocess_batch(make_q_batch())

    # 11 levels: the q01..q99 range maps to 0..10, and out-of-range values clamp.
    assert prompts(model) == [
        "Task: put the cup in the box\nState: 0 5\nActions:\n0: 0 0\n1: 5 5\n2: 10 10\n"
        "Estimate how well the task is progressing.",
        "Task: open the drawer\nState: 10 10\nActions:\n0: 2 5\n1: pad\n2: pad\n"
        "Estimate how well the task is progressing.",
    ]


def test_different_actions_give_different_critic_inputs_for_the_same_observation():
    model = make_q_critic()
    batch = make_q_batch()
    other = make_q_batch()
    other["action"] = other["action"].flip(1)

    model.preprocess_batch(batch)
    model.preprocess_batch(other)

    first, second = prompts(model)[:2], prompts(model)[2:]
    assert first[0] != second[0] and first[1] != second[1]
    # The observation part of the prompt is unchanged; only the action text differs.
    assert first[0].split("Actions:")[0] == second[0].split("Actions:")[0]


def test_disabling_actions_or_state_removes_them_from_the_prompt():
    model = make_q_critic(use_actions=False)

    model.preprocess_batch(make_q_batch())

    text = prompts(model)[0]
    assert "State:" in text and "Actions" not in text and "\n\n" not in text
    state_free = make_q_critic(use_state=False)
    state_free.preprocess_batch(make_q_batch())
    assert "State:" not in prompts(state_free)[0] and "Actions:" in prompts(state_free)[0]


def test_elapsed_step_is_written_into_the_prompt_only_when_enabled():
    batch = make_q_batch()
    batch["frame_index"] = torch.tensor([0, 312])

    model = make_q_critic(use_timestep=True)
    model.preprocess_batch(batch)

    assert prompts(model)[0].startswith("Task: put the cup in the box\nStep: 0\nState:")
    assert prompts(model)[1].startswith("Task: open the drawer\nStep: 312\nState:")
    off = make_q_critic()
    off.preprocess_batch(batch)
    assert all("Step:" not in text for text in prompts(off))


def test_elapsed_step_is_required_when_enabled():
    model = make_q_critic(use_timestep=True)

    with pytest.raises(ValueError, match="frame_index"):
        model.preprocess_batch(make_q_batch())


def test_action_chunk_must_match_the_configured_horizon():
    model = make_q_critic(action_horizon=2)

    with pytest.raises(ValueError, match="shape"):
        model.preprocess_batch(make_q_batch())


def test_state_and_actions_are_required_when_enabled():
    model = make_q_critic()
    batch = make_q_batch()
    del batch["observation.state"]
    with pytest.raises(ValueError, match="observation.state"):
        model.preprocess_batch(batch)
    batch = make_q_batch()
    del batch["action"]
    with pytest.raises(ValueError, match="action"):
        model.preprocess_batch(batch)


def test_missing_action_padding_mask_means_no_padding():
    model = make_q_critic()
    batch = make_q_batch()
    del batch["action_is_pad"]

    model.preprocess_batch(batch)

    assert "pad" not in prompts(model)[1].split("Actions:")[1]


def test_configure_dataset_requires_quantile_statistics():
    model = make_critic(use_state=True)

    with pytest.raises(ValueError, match="q01/q99"):
        model.configure_dataset(SimpleNamespace(stats={"observation.state": {"mean": [0.0]}}))
    with pytest.raises(ValueError, match="q01/q99"):
        model.configure_dataset(SimpleNamespace(stats=None))
    with pytest.raises(RuntimeError, match="configure_dataset"):
        make_critic(use_state=True).preprocess_batch(make_q_batch())


def test_constant_features_quantize_without_dividing_by_zero():
    model = make_critic(use_state=True)
    model.configure_dataset(
        SimpleNamespace(stats={"observation.state": {"q01": [3.0, 3.0], "q99": [3.0, 3.0]}})
    )

    levels = model._quantize("observation.state", torch.tensor([[3.0, 4.0]]))

    assert levels.tolist() == [[0, 10]]


class LoraBackbone(torch.nn.Module):
    """Mimics Qwen3.5's module layout: ``language_model.*`` and ``visual.*`` linears."""

    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.embed = torch.nn.Embedding(16, 2048)
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.q_proj = torch.nn.Linear(2048, 8, bias=False)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_proj = torch.nn.Linear(2048, 8, bias=False)
        layer.mlp.not_targeted = torch.nn.Linear(2048, 8, bias=False)
        self.language_model.layers = torch.nn.ModuleList([layer])
        self.visual = torch.nn.Module()
        # Same name as a targeted layer, but in the vision tower: must stay untouched.
        self.visual.q_proj = torch.nn.Linear(4, 2048, bias=False)

    def forward(self, input_ids, attention_mask=None, pixel_values=None, **kwargs):
        layer = self.language_model.layers[0]
        hidden = self.language_model.embed(input_ids)
        hidden = hidden + layer.self_attn.q_proj(hidden).sum(-1, keepdim=True)
        hidden = hidden + layer.mlp.gate_proj(hidden).sum(-1, keepdim=True)
        hidden = hidden + layer.mlp.not_targeted(hidden).sum(-1, keepdim=True)
        hidden = hidden + self.visual.q_proj(pixel_values.to(hidden.dtype)).sum()
        return SimpleNamespace(last_hidden_state=hidden)


LORA = {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "gate_proj"]}


def make_lora_critic(dtype=torch.float32):
    model = make_critic(train_mode="lora", strategy="lora")
    model.backbone = LoraBackbone().to(dtype)
    model.backbone.requires_grad_(False)
    model._apply_lora(LORA)
    return model


def lora_inputs():
    return {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.long),
        "pixel_values": torch.ones(2, 4),
    }


def test_lora_adapts_only_targeted_language_model_layers():
    model = make_lora_critic()

    adapted = {n.split(".lora_")[0] for n, _ in model.named_parameters() if ".lora_" in n}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}

    assert len(adapted) == 2
    assert all("language_model" in n for n in adapted)
    assert any(n.endswith("self_attn.q_proj") for n in adapted)
    assert any(n.endswith("mlp.gate_proj") for n in adapted)
    assert not any("not_targeted" in n or "visual" in n for n in adapted)
    # Only the adapters and the value head train; the vision tower stays frozen.
    assert all(".lora_" in n or n.startswith("value_head") for n in trainable)
    assert not any("visual" in n for n in trainable)
    assert any(".lora_A." in n for n in trainable) and any(".lora_B." in n for n in trainable)


def test_lora_adapters_and_head_stay_fp32_over_a_bf16_base():
    model = make_lora_critic(dtype=torch.bfloat16)

    dtypes = {
        "adapter": {p.dtype for n, p in model.named_parameters() if ".lora_" in n},
        "head": {p.dtype for n, p in model.named_parameters() if n.startswith("value_head")},
        "base": {model.backbone.base_model.model.language_model.embed.weight.dtype},
    }

    assert dtypes == {
        "adapter": {torch.float32}, "head": {torch.float32}, "base": {torch.bfloat16},
    }
    logits = model(lora_inputs())["logits"]
    assert logits.dtype == torch.float32 and logits.shape == (2, NUM_BINS)


def test_lora_gradients_reach_only_adapters_and_head():
    model = make_lora_critic()
    batch = make_batch()
    outputs = model(lora_inputs())

    model.compute_loss(batch, outputs).backward()

    grads = {n: p.grad is not None for n, p in model.named_parameters()}
    assert all(has_grad for n, has_grad in grads.items() if ".lora_B." in n or n.startswith("value_head"))
    assert not any(has_grad for n, has_grad in grads.items() if "embed" in n or "visual" in n)


def test_lora_optimizer_groups_use_separate_rates_and_no_vision_group():
    model = make_lora_critic()
    model.config["finetuning"]["optimizer"]["lora_learning_rate"] = 1e-4

    groups = model.optimizer_parameter_groups()

    rates = sorted(group["lr"] for group in groups)
    assert rates == [5e-5, 1e-4]
    by_rate = {group["lr"]: group["params"] for group in groups}
    lora_names = {id(p): n for n, p in model.named_parameters()}
    assert all(".lora_" in lora_names[id(p)] for p in by_rate[1e-4])
    assert all(lora_names[id(p)].startswith("value_head") for p in by_rate[5e-5])


def test_lora_checkpoint_holds_only_trainable_tensors_and_round_trips():
    model = make_lora_critic()
    for name, parameter in model.named_parameters():
        if ".lora_B." in name:
            torch.nn.init.constant_(parameter, 0.5)

    name, tensors = model.training_checkpoint_artifact()

    assert name == "lora.safetensors"
    assert all(".lora_" in key or key.startswith("value_head") for key in tensors)
    restored = make_lora_critic()
    restored.load_training_checkpoint_artifact(name, tensors)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in tensors.items())
    with pytest.raises(ValueError, match="does not match"):
        restored.load_training_checkpoint_artifact("model.safetensors", tensors)


def test_success_mass_metric_reads_probability_below_the_failure_penalty():
    from open_badger.data.returns import ReturnConfig, classes_to_returns

    model = make_critic()
    model.config["value"] = {"num_bins": NUM_BINS, "failure_penalty": 1200.0, "max_episode_length": 1200}
    grid = classes_to_returns(torch.arange(NUM_BINS), ReturnConfig.from_mapping(model.config["value"]))
    best_success = int((grid > -1200.0).sum())  # classes 0..99 are success-only
    assert best_success == 100
    probabilities = torch.zeros(2, NUM_BINS)
    probabilities[0, 5] = 1.0       # confident success
    probabilities[1, 150] = 1.0     # confident failure
    outputs = {"logits": probabilities.log().clamp(min=-30), "probabilities": probabilities}
    batch = make_batch()
    batch["success"] = torch.tensor([True, False])

    metrics = model.compute_metrics(batch, outputs)

    assert metrics["pred_success_mass"].item() == 0.5
    assert metrics["true_success_rate"].item() == 0.5


def test_success_mass_metric_is_skipped_without_a_fixed_episode_length():
    model = make_critic()
    model.config["value"] = {"max_episode_length": None}
    probabilities = torch.full((2, NUM_BINS), 1.0 / NUM_BINS)

    metrics = model.compute_metrics(make_batch(), {"logits": probabilities.log(), "probabilities": probabilities})

    assert "pred_success_mass" not in metrics


def test_audit_reports_lora_coverage_and_a_clean_bill_of_health():
    from open_badger.training.audit import (
        format_report,
        summarize_optimizer,
        summarize_parameters,
    )

    model = make_lora_critic(dtype=torch.bfloat16)
    model.config["finetuning"]["optimizer"]["lora_learning_rate"] = 1e-4

    summary = summarize_parameters(model)
    optimizer = summarize_optimizer(torch.optim.AdamW(model.optimizer_parameter_groups()), model)

    categories = summary["categories"]
    assert categories["vision"]["trainable"] == 0 and categories["base"]["trainable"] == 0
    assert categories["lora"]["params"] == categories["lora"]["trainable"] > 0
    assert categories["lora"]["dtypes"] == {"float32"} and categories["value_head"]["dtypes"] == {"float32"}
    assert categories["base"]["dtypes"] == {"bfloat16"}
    assert summary["lora_modules"] == {"gate_proj": 1, "q_proj": 1}  # the vision q_proj is not adapted
    assert summary["trainable"] == categories["lora"]["trainable"] + categories["value_head"]["trainable"]
    assert summary["violations"] == [] and optimizer["problems"] == []
    assert sorted(g["lr"] for g in optimizer["groups"]) == [5e-5, 1e-4]
    report = format_report(summary, optimizer)
    assert "checks: OK" in report and "lora" in report and "% trainable" in report


def test_audit_flags_a_leaky_lora_setup_and_a_broken_optimizer():
    from open_badger.training.audit import summarize_optimizer, summarize_parameters

    model = make_lora_critic()
    model.backbone.base_model.model.visual.q_proj.weight.requires_grad_(True)  # vision leaks into training

    summary = summarize_parameters(model)

    assert any("vision parameters train in lora mode" in v for v in summary["violations"])
    partial = torch.optim.AdamW([p for n, p in model.named_parameters() if n.startswith("value_head")])
    problems = summarize_optimizer(partial, model)["problems"]
    assert problems == ["optimizer parameters do not match the trainable parameters"]


def test_audit_collapses_repeated_image_tokens_for_readable_prompts():
    from open_badger.training.audit import collapse_repeats

    text = "<|vision_start|>" + "<|image_pad|>" * 64 + "<|vision_end|>Task: x <|image_pad|>"

    assert collapse_repeats(text, "<|image_pad|>") == (
        "<|vision_start|><|image_pad|>x64<|vision_end|>Task: x <|image_pad|>"
    )


def test_qwen_head_width_follows_head_hidden_dim():
    model = RECAPCritic.__new__(RECAPCritic)
    model.num_value_bins = NUM_BINS

    linear = model._make_value_head(2048, {})
    mlp = model._make_value_head(2048, {"head_hidden_dim": 512})

    assert isinstance(linear, torch.nn.Linear) and linear.in_features == 2048
    assert [type(layer).__name__ for layer in mlp] == ["Linear", "GELU", "Linear"]
    assert sum(p.numel() for p in mlp.parameters()) == 2048 * 512 + 512 + 512 * NUM_BINS + NUM_BINS
