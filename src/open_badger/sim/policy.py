"""The GR00T policies under evaluation (simulation image only).

Every policy is the official ``Gr00tPolicy`` with the ``panda_omron`` data config, the checkpoint's own normalization
statistics (``experiment_cfg/metadata.json``) and 4 denoising steps. For RECAP and RECAP+ the advantage indicator is put into
the rendered prompt exactly where training put it (``open_badger.groot.data.append_indicator``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

INDICATORS = {"positive": 1, "negative": 0}


def episode_seed(task: str, episode: int, base: int = 0) -> int:
    """One seed per scene, the same for every policy, so the policies' sampling noise is paired too."""
    digest = hashlib.sha256(f"{base}/{task}/{episode}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def add_indicator(text_list: list[str], instruction: str, indicator: str | None) -> list[str]:
    """The rendered prompts with the advantage indicator after the instruction (unchanged without an indicator)."""
    if indicator is None:
        return list(text_list)
    from open_badger.groot.data import append_indicator

    return [append_indicator(prompt, instruction, INDICATORS[indicator]) for prompt in text_list]


def install_indicator(policy: Any, indicator: str | None) -> None:
    """Make the policy's GR00T transform render every prompt with ``indicator``."""
    if indicator is None:
        return
    if indicator not in INDICATORS:
        raise ValueError(f"Unknown indicator {indicator!r}; expected one of {sorted(INDICATORS)}.")
    from gr00t.model.transforms import GR00TTransform

    transforms = [t for t in policy._modality_transform.transforms if isinstance(t, GR00TTransform)]
    if len(transforms) != 1:
        raise RuntimeError(f"Expected one GR00TTransform in the policy's transforms, found {len(transforms)}.")
    transform = transforms[0]
    original = transform._apply_vlm_processing

    def with_indicator(batch: dict) -> Any:
        language = batch["language"][0] if isinstance(batch["language"], list) else batch["language"]
        out = original(batch)
        content = out["eagle_content"]
        content["text_list"] = add_indicator(content["text_list"], str(language), indicator)
        return out

    object.__setattr__(transform, "_apply_vlm_processing", with_indicator)


def load_policy(checkpoint: Path, settings: Mapping[str, Any], indicator: str | None, device: str = "cuda") -> Any:
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy

    data_config = DATA_CONFIG_MAP[settings["data_config"]]
    policy = Gr00tPolicy(
        model_path=str(checkpoint), embodiment_tag=settings["embodiment_tag"], modality_config=data_config.modality_config(),
        modality_transform=data_config.transform(), denoising_steps=int(settings["denoising_steps"]), device=device,
    )
    install_indicator(policy, indicator)
    return policy


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
