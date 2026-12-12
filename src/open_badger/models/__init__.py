"""Policies and critics, built by name through :class:`ModelRegistry`.

Importing this package registers every model: ``base`` holds the registry, ``vla`` the policy adapters and
``critics`` the value critics.
"""

from .base import Model, ModelRegistry
from .critics import (
    DINOv2ImageCritic,
    FactorizedLatentCritic,
    ImageCritic,
    LatentCritic,
    RECAPCritic,
    ResNet18ImageCritic,
    ValueCritic,
    VJEPAImageCritic,
)
from .vla import MolmoAct2

__all__ = [
    "DINOv2ImageCritic",
    "FactorizedLatentCritic",
    "ImageCritic",
    "LatentCritic",
    "Model",
    "ModelRegistry",
    "MolmoAct2",
    "RECAPCritic",
    "ResNet18ImageCritic",
    "VJEPAImageCritic",
    "ValueCritic",
]
