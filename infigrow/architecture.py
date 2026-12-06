"""Architecture definitions: where layers, experts and routers live in a checkpoint.

Each supported model is one JSON file in ``infigrow/models``. A definition only
names what growth needs to find (layer and expert prefixes, router tensors, config fields);
every other tensor is copied as is.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

LAYER_INDEX = "${layer_index}"
EXPERT_INDEX = "${expert_index}"
ROUTER_TYPES = ("softmax", "sigmoid")
MOE_LAYER_STYLES = ("first_k_dense", "dense_list")


def _template_regex(template: str, placeholder: str) -> re.Pattern[str]:
    head, tail = template.split(placeholder)
    return re.compile(re.escape(head) + r"(\d+)" + re.escape(tail))


@dataclass(frozen=True)
class MoEInfo:
    num_experts_key: tuple[str, ...]  # alternatives; the first one present in config.json is used
    top_k_key: str
    router_weight: str
    router_type: str
    router_bias: str | None = None
    experts: str | None = None
    experts_fused: tuple[str, ...] = ()
    expert_axis: int = 0
    # how config.json records dense vs MoE layers:
    # "first_k_dense": layers [0, config[moe_layers_key]) are dense, the rest MoE;
    # "dense_list": config[moe_layers_key] lists the dense layers; moe_layers_step_key (if any) is reset to 1
    moe_layers_style: str | None = None
    moe_layers_key: str | None = None
    moe_layers_step_key: str | None = None
    num_groups_key: str | None = None

    def __post_init__(self) -> None:
        if self.router_type not in ROUTER_TYPES:
            raise ValueError(f"router_type must be one of {ROUTER_TYPES}")
        if self.experts is None and not self.experts_fused:
            raise ValueError("an MoE definition needs 'experts' and/or 'experts_fused'")
        if self.experts is not None and EXPERT_INDEX not in self.experts:
            raise ValueError(f"'experts' must contain {EXPERT_INDEX}")
        if not self.num_experts_key:
            raise ValueError("'num_experts_key' must name at least one config field")
        if self.moe_layers_style is not None:
            if self.moe_layers_style not in MOE_LAYER_STYLES:
                raise ValueError(f"moe_layers_style must be one of {MOE_LAYER_STYLES}")
            if self.moe_layers_key is None:
                raise ValueError("moe_layers_style needs moe_layers_key")

    def resolve_num_experts_key(self, config: dict) -> str:
        for key in self.num_experts_key:
            if key in config:
                return key
        raise ValueError(f"config.json has none of {self.num_experts_key} for the expert count")

    @cached_property
    def _expert_re(self) -> re.Pattern[str] | None:
        return _template_regex(self.experts, EXPERT_INDEX) if self.experts else None

    def split_expert(self, suffix: str) -> tuple[int, str] | None:
        """Split a layer-relative name into (expert index, rest) if it is a per-expert tensor."""
        match = self._expert_re.match(suffix) if self._expert_re else None
        return (int(match.group(1)), suffix[match.end() :]) if match else None

    def expert_key(self, expert: int, rest: str) -> str:
        return self.experts.replace(EXPERT_INDEX, str(expert)) + rest


@dataclass(frozen=True)
class ArchInfo:
    model_type: str
    architectures: tuple[str, ...] = ()
    num_layers_key: str = "num_hidden_layers"
    layer_prefix: str = "model.layers.${layer_index}."
    per_layer_keys: tuple[str, ...] = ()
    extra_layers_key: str | None = None
    moe: MoEInfo | None = None

    def __post_init__(self) -> None:
        if LAYER_INDEX not in self.layer_prefix:
            raise ValueError(f"'layer_prefix' must contain {LAYER_INDEX}")

    @cached_property
    def _layer_re(self) -> re.Pattern[str]:
        return _template_regex(self.layer_prefix, LAYER_INDEX)

    def split_layer_key(self, key: str) -> tuple[int, str] | None:
        """Split a tensor name into (layer index, layer-relative name), or None if not in a layer."""
        match = self._layer_re.match(key)
        return (int(match.group(1)), key[match.end() :]) if match else None

    def layer_key(self, layer: int, suffix: str) -> str:
        return self.layer_prefix.replace(LAYER_INDEX, str(layer)) + suffix

    def num_layers(self, config: dict) -> int:
        return int(config[self.num_layers_key])

    def num_extra_layers(self, config: dict) -> int:
        """Layers stored after the last regular layer, e.g. DeepSeek's multi-token-prediction layers."""
        return int(config.get(self.extra_layers_key) or 0) if self.extra_layers_key else 0

    def moe_layers(self, keys: list[str]) -> set[int]:
        """Indices of the layers that have a router."""
        if self.moe is None:
            return set()
        return {
            split[0]
            for key in keys
            if (split := self.split_layer_key(key)) and split[1] == self.moe.router_weight
        }


def parse_architecture(data: dict) -> ArchInfo:
    data = dict(data)
    moe = data.pop("moe", None)
    if moe is not None:
        moe = dict(moe)
        for key in ("num_experts_key", "experts_fused"):
            value = moe.get(key, ())
            moe[key] = (value,) if isinstance(value, str) else tuple(value)
        moe = MoEInfo(**moe)
    for key in ("architectures", "per_layer_keys"):
        data[key] = tuple(data.get(key, ()))
    return ArchInfo(**data, moe=moe)


def load_architecture(path: str | Path) -> ArchInfo:
    path = Path(path)
    try:
        return parse_architecture(json.loads(path.read_text()))
    except (TypeError, ValueError) as err:
        raise ValueError(f"invalid architecture file {path}: {err}") from None


@cache
def builtin_architectures() -> tuple[ArchInfo, ...]:
    files = sorted((Path(__file__).parent / "models").glob("*.json"))
    return tuple(load_architecture(f) for f in files)


def get_architecture(config: dict, path: str | Path | None = None) -> ArchInfo:
    """Return the definition at ``path`` if given, else the built-in one matching ``config``."""
    if path is not None:
        return load_architecture(path)
    names = config.get("architectures") or ()
    for arch in builtin_architectures():
        if arch.model_type == config.get("model_type") or set(names) & set(arch.architectures):
            return arch
    supported = ", ".join(sorted(a.model_type for a in builtin_architectures()))
    raise ValueError(
        f"unsupported model_type {config.get('model_type')!r} (supported: {supported}); "
        "pass a definition with 'architecture: <file.json>' in the config"
    )
