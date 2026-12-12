"""Critics, built by name through :class:`ModelRegistry`.

Importing this package registers every model: ``base`` holds the registry and ``critics`` the value critics.
"""

from .base import Model, ModelRegistry
from .critics import ImageCritic, LatentCritic, ResNet18ImageCritic, ValueCritic

__all__ = [
    "ImageCritic",
    "LatentCritic",
    "Model",
    "ModelRegistry",
    "ResNet18ImageCritic",
    "ValueCritic",
]
