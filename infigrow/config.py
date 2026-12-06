"""Grow settings, built from the command line in ``__main__.py``."""

from __future__ import annotations

import re
from dataclasses import dataclass

SELECTIONS = ("all", "lowest_bias", "expert_idx")


@dataclass(frozen=True)
class DepthConfig:
    """Either stack source layer ranges in order (each half-open: ``[start, end)``), or repeat every
    source layer ``repeat_layers`` times in place (interposition: l1 x k, l2 x k, ...)."""

    slices: tuple[tuple[int, int], ...] | None = None  # e.g. ((0, 3), (1, 4))
    repeat_layers: int | None = None  # e.g. 2 -> [0, 0, 1, 1, 2, 2, ...]

    def __post_init__(self) -> None:
        if (self.slices is None) == (self.repeat_layers is None):
            raise ValueError("depth needs exactly one of slices and repeat_layers")
        if self.repeat_layers is not None and self.repeat_layers < 2:
            raise ValueError("repeat_layers must be >= 2")
        if self.slices is not None and not self.slices:
            raise ValueError("depth needs at least one layer range")
        for start, end in self.slices or ():
            if not 0 <= start < end:
                raise ValueError(f"invalid layer range {start}:{end}")


@dataclass(frozen=True)
class WidthConfig:
    """Grow every MoE layer to ``num_experts`` routed experts by copying existing ones."""

    num_experts: int
    selection: str = "all"
    noise: float = 0.01
    top_k: int | None = None
    seed: int = 0
    expert_idx: tuple[int, ...] | None = None  # e.g. (3, 17, 42, 60), for selection "expert_idx"

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}")
        if self.noise < 0:
            raise ValueError("noise must be >= 0")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if (self.selection == "expert_idx") != (self.expert_idx is not None):
            raise ValueError("expert_idx is required by, and only used with, selection 'expert_idx'")


@dataclass(frozen=True)
class GrowConfig:
    model: str
    depth: DepthConfig | None = None
    width: WidthConfig | None = None
    architecture: str | None = None

    def __post_init__(self) -> None:
        if self.depth is None and self.width is None:
            raise ValueError("nothing to grow: give depth and/or width settings")


def parse_layer_ranges(text: str) -> tuple[tuple[int, int], ...]:
    """Parse ``"0:22,5:27"`` into ``((0, 22), (5, 27))``."""
    ranges = []
    for part in text.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", part)
        if not match:
            raise ValueError(f"invalid layer range {part!r}; use start:end, e.g. 0:22,5:27")
        ranges.append((int(match.group(1)), int(match.group(2))))
    return tuple(ranges)


def parse_expert_idx(text: str) -> tuple[int, ...]:
    """Parse ``"3,17,42"`` into ``(3, 17, 42)``."""
    if not re.fullmatch(r"\s*\d+\s*(,\s*\d+\s*)*", text):
        raise ValueError(f"invalid expert indices {text!r}; use e.g. 3,17,42")
    return tuple(int(part) for part in text.split(","))
