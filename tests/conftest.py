import json
from pathlib import Path

import pytest
import torch

from infigrow.io import TensorWriter

HIDDEN = 64


def write_checkpoint(path: Path, config: dict, tensors: dict, shard_size: int = 10**12) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "tokenizer.json").write_text("{}")
    with TensorWriter(path, shard_size) as writer:
        for key, tensor in tensors.items():
            writer.save(key, tensor)
    return path


def _attention(prefix: str) -> dict:
    return {
        f"{prefix}input_layernorm.weight": torch.randn(HIDDEN),
        f"{prefix}self_attn.q_proj.weight": torch.randn(HIDDEN, HIDDEN),
        f"{prefix}self_attn.o_proj.weight": torch.randn(HIDDEN, HIDDEN),
    }


def _globals() -> dict:
    return {
        "model.embed_tokens.weight": torch.randn(32, HIDDEN),
        "model.norm.weight": torch.randn(HIDDEN),
        "lm_head.weight": torch.randn(32, HIDDEN),
    }


@pytest.fixture
def dense_model(tmp_path):
    """A 4-layer qwen3-style dense checkpoint, written in 3+ shards."""
    tensors = _globals()
    for i in range(4):
        tensors |= _attention(f"model.layers.{i}.")
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(2 * HIDDEN, HIDDEN)
    config = {"model_type": "qwen3", "num_hidden_layers": 4, "layer_types": ["a", "b", "c", "d"]}
    return write_checkpoint(tmp_path / "dense", config, tensors, shard_size=40_000)


@pytest.fixture
def deepseek_model(tmp_path):
    """DeepSeek-V3 style: layer 0 dense, layers 1-3 MoE with 4 experts, one MTP layer (index 4)."""
    tensors = _globals()
    for i in range(5):
        prefix = f"model.layers.{i}."
        tensors |= _attention(prefix)
        if i == 0:
            tensors[prefix + "mlp.up_proj.weight"] = torch.randn(2 * HIDDEN, HIDDEN)
            continue
        tensors[prefix + "mlp.gate.weight"] = torch.randn(4, HIDDEN)
        tensors[prefix + "mlp.gate.e_score_correction_bias"] = torch.tensor([0.3, -0.2, 0.1, -0.5])
        tensors[prefix + "mlp.shared_experts.up_proj.weight"] = torch.randn(16, HIDDEN)
        for e in range(4):
            tensors[prefix + f"mlp.experts.{e}.up_proj.weight"] = torch.randn(16, HIDDEN)
            tensors[prefix + f"mlp.experts.{e}.down_proj.weight"] = torch.randn(HIDDEN, 16)
    config = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 4,
        "num_nextn_predict_layers": 1,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 1,
    }
    return write_checkpoint(tmp_path / "deepseek", config, tensors)


@pytest.fixture
def fused_model(tmp_path):
    """A model whose experts are stored fused along axis 0, described by a custom JSON."""
    tensors = _globals()
    for i in range(2):
        prefix = f"model.layers.{i}."
        tensors |= _attention(prefix)
        tensors[prefix + "mlp.router.weight"] = torch.randn(4, HIDDEN)
        tensors[prefix + "mlp.experts.gate_up_proj"] = torch.randn(4, HIDDEN, 32)
        tensors[prefix + "mlp.experts.down_proj"] = torch.randn(4, 16, HIDDEN)
    config = {
        "model_type": "fused_moe",
        "num_hidden_layers": 2,
        "num_local_experts": 4,
        "experts_per_token": 2,
    }
    path = write_checkpoint(tmp_path / "fused", config, tensors)
    arch = {
        "model_type": "fused_moe",
        "moe": {
            "num_experts_key": "num_local_experts",
            "top_k_key": "experts_per_token",
            "router_weight": "mlp.router.weight",
            "router_type": "softmax",
            "experts_fused": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        },
    }
    (tmp_path / "fused_moe.json").write_text(json.dumps(arch))
    return path, tmp_path / "fused_moe.json"
