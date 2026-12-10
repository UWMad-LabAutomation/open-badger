"""Load the V-JEPA 2.1 ViT-B image encoder from Meta's repository.

The repository's own ``torch.hub`` entry points on main download weights from
``http://localhost:8300``, so this builds the encoder with its model code and loads the published
weights directly. Code and weights are fetched into a cache directory unless ``code_dir`` and
``weights_path`` point at local copies.
"""

from __future__ import annotations

import os
import sys
import tarfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

DEFAULT_REPOSITORY = "facebookresearch/vjepa2"
HUB_ENTRY_POINT = "vjepa2_1_vit_base_384"
CHECKPOINT_KEY = "ema_encoder"


def default_cache_dir() -> Path:
    """Directory for V-JEPA code and weights: ``$HF_HOME/vjepa2``."""
    root = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(root) / "vjepa2"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with urllib.request.urlopen(url) as response, partial.open("wb") as handle:  # noqa: S310
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    partial.replace(destination)


def _strip_top_directory(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in tar.getmembers():
        _, _, rest = member.name.partition("/")
        if rest:
            member.name = rest
            members.append(member)
    return members


def ensure_source(repository: str, revision: str, cache_dir: Path) -> Path:
    """Directory holding the repository's code at the pinned ``revision`` (downloaded once)."""
    if not revision:
        raise ValueError("model.checkpoint.revision must pin a vjepa2 commit to download its code.")
    target = cache_dir / "code" / revision
    if (target / "src" / "hub" / "backbones.py").is_file():
        return target
    archive = cache_dir / "code" / f"{revision}.tar.gz"
    _download(f"https://github.com/{repository}/archive/{revision}.tar.gz", archive)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data", members=_strip_top_directory(tar))
    archive.unlink()
    return target


def ensure_weights(url: str, cache_dir: Path) -> Path:
    """Local path of the weights at ``url``, downloading them on first use."""
    destination = cache_dir / "weights" / url.rsplit("/", 1)[-1]
    if not destination.is_file():
        _download(url, destination)
    return destination


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def encode_clips(
    encoder: nn.Module, frames: torch.Tensor, image_size: tuple[int, int]
) -> torch.Tensor:
    """Encode ``[clips, time, 3, H, W]`` frames in [0, 1] into ``[clips, tokens, embed_dim]``.

    Tokens are ordered (tubelet, row, column), as the encoder's Conv3d patch embedding flattens them.
    """
    clips, time = frames.shape[:2]
    x = frames.flatten(0, 1).float()
    if tuple(x.shape[-2:]) != tuple(image_size):
        x = nn.functional.interpolate(
            x, size=tuple(image_size), mode="bilinear", antialias=True, align_corners=False
        )
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    x = ((x.clamp(0.0, 1.0) - mean) / std).view(clips, time, 3, *image_size).transpose(1, 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return encoder(x)


def load_vjepa2_1_encoder(checkpoint_config: Mapping[str, Any]) -> nn.Module:
    """Build the pretrained V-JEPA 2.1 ViT-B encoder (``embed_dim`` 768, about 80M parameters)."""
    cache_dir = Path(checkpoint_config.get("cache_dir") or default_cache_dir())
    code_dir = checkpoint_config.get("code_dir")
    code_dir = (
        Path(code_dir).expanduser()
        if code_dir
        else ensure_source(
            str(checkpoint_config.get("repo_id") or DEFAULT_REPOSITORY),
            str(checkpoint_config.get("revision") or ""),
            cache_dir,
        )
    )
    weights = checkpoint_config.get("weights_path")
    if weights:
        weights = Path(weights).expanduser()
    else:
        url = checkpoint_config.get("weights_url")
        if not url:
            raise ValueError("Set model.checkpoint.weights_path or model.checkpoint.weights_url.")
        weights = ensure_weights(str(url), cache_dir)

    # The repository imports itself as `src` and `app`, lazily, so the path stays set during the build.
    sys.path.insert(0, str(code_dir))
    try:
        from src.hub import backbones  # type: ignore[import-not-found]

        encoder, _predictor = getattr(backbones, HUB_ENTRY_POINT)(pretrained=False)
    finally:
        sys.path.remove(str(code_dir))

    state = torch.load(weights, map_location="cpu", weights_only=True)
    encoder.load_state_dict(backbones._clean_backbone_key(state[CHECKPOINT_KEY]), strict=True)
    return encoder
