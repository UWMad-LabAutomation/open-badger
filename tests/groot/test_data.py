import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from open_badger.groot.data import (
    CONDITIONED_KEY,
    LANGUAGE_KEY,
    SubsetSamples,
    append_indicator,
    sample_rows,
)

INSTRUCTION = "Open the left drawer."
PROMPT = f"<|im_start|>user\n<image-1><image-2>{INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n"


class FakeDataset:
    def __init__(self):
        self.calls = []

    def get_step_data(self, episode, frame):
        self.calls.append((episode, frame))
        return {LANGUAGE_KEY: [INSTRUCTION]}

    def transforms(self, raw):
        return {"eagle_content": {"text_list": [PROMPT], "image_inputs": [1, 2]}, "action": np.zeros((16, 32))}


def samples():
    return pd.DataFrame({
        "task": ["A", "A", "A"], "episode": [0, 0, 1], "source_episode": [10, 10, 11], "anchor_frame": [0, 16, 0],
        "label": [1, 0, 1], "weight": [0.25, 1.0, 1.0], "group": ["success", "success", "failure"],
    })


def test_indicator_follows_the_instruction_on_its_own_line():
    out = append_indicator(PROMPT, INSTRUCTION, 1)
    assert out == PROMPT.replace(INSTRUCTION, f"{INSTRUCTION}\nAdvantage: positive")
    assert "Advantage: negative" in append_indicator(PROMPT, INSTRUCTION, 0)
    with pytest.raises(ValueError, match="not found"):
        append_indicator(PROMPT, "Close it.", 1)


def test_conditioned_samples_carry_the_indicator_prompt_label_and_weight():
    fake = FakeDataset()
    data = SubsetSamples({"A": fake}, samples(), conditioned=True)
    item = data[1]
    assert fake.calls == [(10, 16)]
    assert item["eagle_content"]["text_list"] == [PROMPT]
    assert item[CONDITIONED_KEY]["text_list"] == [append_indicator(PROMPT, INSTRUCTION, 0)]
    assert item[CONDITIONED_KEY]["image_inputs"] is item["eagle_content"]["image_inputs"]
    assert item["advantage_label"] == 0 and item["chunk_weight"] == 1.0
    assert data[0]["chunk_weight"] == np.float32(0.25)


def test_sl_samples_have_no_indicator_inputs():
    item = SubsetSamples({"A": FakeDataset()}, samples(), conditioned=False)[0]
    assert CONDITIONED_KEY not in item and "advantage_label" not in item
    assert item["eagle_content"]["text_list"] == [PROMPT]


def test_conditioned_samples_need_labels():
    with pytest.raises(ValueError, match="label"):
        SubsetSamples({"A": FakeDataset()}, samples().drop(columns="label"), conditioned=True)


def test_sl_uses_the_successes_and_recap_all_of_them_in_a_fixed_order():
    table = samples().sample(frac=1.0, random_state=0)
    assert len(sample_rows(table, ("success",))) == 2
    both = sample_rows(table, ("success", "failure"))
    assert len(both) == 3
    assert both.equals(sample_rows(table.sample(frac=1.0, random_state=1), ("success", "failure")))
    with pytest.raises(ValueError, match="No samples"):
        sample_rows(table, ("other",))


CHECKPOINT = os.environ.get("OPEN_BADGER_GROOT_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="set OPEN_BADGER_GROOT_CHECKPOINT to a pre-training checkpoint directory (GR00T image)")
def test_official_pipeline_on_real_episodes():
    pytest.importorskip("gr00t.data.dataset")
    from open_badger.groot.data import RecapCollator, build_task_datasets

    root = Path("datasets/robocasa/pretrain_atomic/OpenDrawer/lerobot_old")
    if not root.exists():
        pytest.skip("dataset not available")
    datasets = build_task_datasets({"OpenDrawer": root}, Path(CHECKPOINT))
    table = pd.DataFrame({"task": ["OpenDrawer"] * 2, "source_episode": [0, 3], "anchor_frame": [0, 16], "label": [1, 0], "weight": [0.25, 1.0]})
    batch = RecapCollator()([SubsetSamples(datasets, table, True)[i] for i in range(2)])
    assert batch["action"].shape == (2, 16, 32) and batch["state"].shape == (2, 1, 64)
    assert batch["cond_eagle_input_ids"].shape[1] > batch["eagle_input_ids"].shape[1]
    assert batch["eagle_pixel_values"].shape == batch["cond_eagle_pixel_values"].shape
    assert batch["advantage_label"].tolist() == [1, 0]
