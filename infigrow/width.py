"""Width growth: add routed experts to every MoE layer by copying existing ones plus noise.

Each added expert copies one existing expert (its "twin"), and so does its router row; the
copies get Gaussian noise of ``noise * std`` to break the symmetry (arXiv:2510.08008, Sec. 3.2).
Router biases are copied without noise. Original experts are left untouched.
"""

from __future__ import annotations

import logging

import torch

from infigrow.architecture import ArchInfo
from infigrow.config import WidthConfig
from infigrow.recipe import AddNoise, Build, IndexSelect, Load, TensorSource, tensor_seed

log = logging.getLogger(__name__)


def build_width(source: TensorSource, config: dict, arch: ArchInfo, width: WidthConfig) -> Build:
    moe = arch.moe
    if moe is None:
        raise ValueError(f"{arch.model_type} has no MoE definition; width growth needs an MoE model")
    experts_key = moe.resolve_num_experts_key(config) # 
    num_old = int(config[experts_key])
    num_new = width.num_experts
    if num_new <= num_old:
        raise ValueError(f"num_experts={num_new} must exceed the current {num_old}")
    groups = int(config.get(moe.num_groups_key) or 1) if moe.num_groups_key else 1
    if groups > 1:
        raise ValueError(f"width growth does not support grouped routing ({moe.num_groups_key}={groups})")

    keys = source.keys() 
    layers = sorted(arch.moe_layers(keys))
    if not layers:
        raise ValueError(f"no tensor matches the router weight '{moe.router_weight}'")
    twins = {}
    for layer in layers:
        bias = None
        if width.selection == "lowest_bias":
            if moe.router_bias is None:
                raise ValueError(f"{arch.model_type} has no router bias for selection 'lowest_bias'")
            bias = source.load(arch.layer_key(layer, moe.router_bias))
        twins[layer] = _choose_twins(
            width.selection, num_new - num_old, num_old, router_bias=bias, expert_idx=width.expert_idx
        )  # e.g. twins = {layer_idx: [expert_idx list]}

    expert_added = tuple(range(num_old, num_new))
    recipes = {}
    for key in keys:
        split = arch.split_layer_key(key)
        if split is None or split[0] not in twins: # embedding, lm_head
            recipes[key] = Load(key)
            continue
        layer, suffix = split
        order = tuple(range(num_old)) + tuple(twins[layer])
        if suffix == moe.router_bias:
            recipes[key] = IndexSelect(Load(key), 0, order)
        elif suffix == moe.router_weight or suffix in moe.experts_fused:
            dim = 0 if suffix == moe.router_weight else moe.expert_axis
            grown = IndexSelect(Load(key), dim, order)
            recipes[key] = AddNoise(grown, width.noise, tensor_seed(width.seed, key), dim, expert_added)
        elif (expert := moe.split_expert(suffix)) is not None:
            index, rest = expert
            recipes[key] = Load(key)
            for slot, twin in zip(expert_added, twins[layer], strict=True):
                if twin == index:
                    dst = arch.layer_key(layer, moe.expert_key(slot, rest))
                    recipes[dst] = AddNoise(Load(key), width.noise, tensor_seed(width.seed, dst))
        else:
            recipes[key] = Load(key)

    new_config = dict(config)
    new_config[experts_key] = num_new
    if width.top_k is not None:
        new_config[moe.top_k_key] = width.top_k
    else:
        log.warning(
            "top_k unchanged (%s); set width.top_k to scale compute with capacity", config.get(moe.top_k_key)
        )
    record = {
        "num_experts": [num_old, num_new],
        "router_type": moe.router_type,
        "twins": {str(layer): twin for layer, twin in twins.items()},
    }
    return Build(source, recipes, new_config, record)


def _choose_twins(
    selection: str,
    num_added: int,
    num_experts: int,
    *,
    router_bias: torch.Tensor | None = None,
    expert_idx: tuple[int, ...] | None = None,
) -> list[int]:
    """Return, for each added expert, the index of the existing expert it copies.

    ``all``: copy every expert the same number of times (num_experts must be a multiple of the old count).
    ``lowest_bias``: copy the experts with the lowest router bias, which the load balancer
    lowers for the experts the router prefers; past one copy each, start again from the lowest.
    ``expert_idx``: copy the given experts, in order (repeats allowed).
    """
    if selection == "expert_idx":
        if len(expert_idx) != num_added:
            raise ValueError(f"expert_idx must list {num_added} experts, one per added expert")
        if any(not 0 <= i < num_experts for i in expert_idx):
            raise ValueError(f"expert_idx must be in [0, {num_experts}), got {list(expert_idx)}")
        return list(expert_idx)
    if selection == "all":
        if num_added % num_experts:
            raise ValueError(
                f"selection 'all' copies every one of the {num_experts} experts the same number of times, "
                f"so num_experts must be a multiple of {num_experts}"
            )
        return list(range(num_experts)) * (num_added // num_experts)
    order = torch.argsort(router_bias.float(), stable=True).tolist()  # lowest_bias
    return [order[i % num_experts] for i in range(num_added)]
