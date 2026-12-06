"""Depth growth: build a taller model by stacking layer ranges of the source.

Works the same for dense and MoE models: a layer is copied with everything in it. Layers stored
after the regular ones (e.g. DeepSeek multi-token prediction) move to the end of the new stack.
"""

from __future__ import annotations

from collections import defaultdict

from infigrow.architecture import ArchInfo
from infigrow.config import DepthConfig
from infigrow.recipe import Build, Load, TensorSource


def build_depth(source: TensorSource, config: dict, arch: ArchInfo, depth: DepthConfig) -> Build:
    layer_map = build_layer_map(depth, arch.num_layers(config)) # e.g. [0, 1, 2, 1, 2, 3]
    targets = defaultdict(list) # {new_layer_index: [source_layer_indices,..,]}
    for new, src in layer_origin(layer_map, arch, config).items():
        targets[src].append(new)

    recipes = {}
    for key in source.keys():
        split = arch.split_layer_key(key)
        if split is None:
            recipes[key] = Load(key)
            continue
        layer, suffix = split
        for new in targets.get(layer, ()):
            recipes[arch.layer_key(new, suffix)] = Load(key)

    new_config = _update_config(config, arch, layer_map, arch.moe_layers(source.keys()))
    return Build(source, recipes, new_config, {"layer_map": layer_map})


def build_layer_map(depth: DepthConfig, num_layers: int) -> list[int]:
    """New layer ``i`` is a copy of source layer ``layer_map[i]``."""
    if depth.repeat_layers is not None:
        return [layer for layer in range(num_layers) for _ in range(depth.repeat_layers)]
    slices = depth.slices
    for start, end in slices:
        if end > num_layers:
            raise ValueError(f"layer_range [{start}, {end}) exceeds the source's {num_layers} layers")
    return [layer for start, end in slices for layer in range(start, end)]  


def layer_origin(layer_map: list[int], arch: ArchInfo, config: dict) -> dict[int, int]:
    """Map every new layer, including moved extra layers, to its source layer."""
    num_layers = arch.num_layers(config)
    origin = dict(enumerate(layer_map))
    for k in range(arch.num_extra_layers(config)):
        origin[len(layer_map) + k] = num_layers + k # keep MTP layers at the end
    return origin


def _update_config(config: dict, arch: ArchInfo, layer_map: list[int], moe_layers: set[int]) -> dict:
    num_layers = arch.num_layers(config)
    new = dict(config)
    new[arch.num_layers_key] = len(layer_map)
    for key in arch.per_layer_keys: #  "layer_types": ["full_attention", ...]
        values = config.get(key)
        if isinstance(values, list) and len(values) == num_layers:
            new[key] = [values[src] for src in layer_map]

    moe = arch.moe
    if moe is None or moe.moe_layers_style is None:
        return new
    dense = [i for i, src in enumerate(layer_map) if src not in moe_layers]
    if moe.moe_layers_style == "first_k_dense":
        if dense != list(range(len(dense))):
            raise ValueError(
                f"{arch.model_type} requires dense layers to come first, "
                f"but this layer map places dense layers at {dense}"
            )
        new[moe.moe_layers_key] = len(dense)
    else:
        new[moe.moe_layers_key] = dense
        if moe.moe_layers_step_key:
            new[moe.moe_layers_step_key] = 1
    return new
