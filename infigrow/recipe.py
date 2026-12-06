"""Tensor recipes: how each output tensor is computed from source tensors, without holding data.

A growth step produces a :class:`Build` mapping every output name to a recipe. A build is also a
lazy view of the grown checkpoint (``keys()`` / ``load()``), so steps can be chained (depth, then
width) and each output tensor is only computed when it is written.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol

import torch


class TensorSource(Protocol):
    def keys(self) -> list[str]: ...

    def load(self, key: str) -> torch.Tensor: ...


@dataclass(frozen=True)
class Load:
    key: str


@dataclass(frozen=True)
class IndexSelect:
    """Take entries ``index`` (in that order, repeats allowed) along ``dim``."""

    src: Recipe
    dim: int
    index: tuple[int, ...]


@dataclass(frozen=True)
class AddNoise:
    """Add Gaussian noise with std ``alpha * std(expert)`` to each expert in ``expert_added``.

    ``expert_added`` are indices along ``dim``, each perturbed relative to its own std;
    ``None`` treats the whole tensor as one expert.
    """

    src: Recipe
    alpha: float
    seed: int
    dim: int = 0
    expert_added: tuple[int, ...] | None = None


Recipe = Load | IndexSelect | AddNoise


@dataclass
class Build:
    """A growth step's output: tensors evaluated lazily on top of ``base``, plus the new config."""

    base: TensorSource
    recipes: dict[str, Recipe] # e.g. {"model.layers.3.mlp.up_proj.weight": Load("model.layers.1.mlp.up_proj.weight"), ...}
    config: dict # e.g. the source config with num_hidden_layers: 6, ...
    record: dict = field(default_factory=dict) # e.g. {"layer_map": [0, 1, 2, 1, 2, 3]}

    def keys(self) -> list[str]:
        return list(self.recipes)

    def load(self, key: str) -> torch.Tensor:
        return apply_recipe(self.recipes[key], self.base)


def tensor_seed(seed: int, key: str) -> int:
    """A per-tensor seed, so noise does not depend on the order tensors are processed in."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def apply_recipe(recipe: Recipe, source: TensorSource) -> torch.Tensor:
    if isinstance(recipe, Load):
        return source.load(recipe.key)
    if isinstance(recipe, IndexSelect):
        tensor = apply_recipe(recipe.src, source)
        return tensor.index_select(recipe.dim, torch.tensor(recipe.index))
    if isinstance(recipe, AddNoise):
        return _add_noise(apply_recipe(recipe.src, source), recipe)
    raise TypeError(f"unknown recipe {recipe!r}")


def _add_noise(tensor: torch.Tensor, recipe: AddNoise) -> torch.Tensor:
    if recipe.alpha == 0:
        return tensor
    generator = torch.Generator().manual_seed(recipe.seed)
    out = tensor.to(torch.float32, copy=True)
    views = [out] if recipe.expert_added is None else [out.select(recipe.dim, i) for i in recipe.expert_added]
    for view in views:
        std = view.std() if view.numel() > 1 else torch.tensor(0.0)
        view.add_(torch.randn(view.shape, generator=generator) * (recipe.alpha * std))
    return out.to(tensor.dtype)
