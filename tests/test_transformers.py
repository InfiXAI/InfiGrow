"""End-to-end checks with real transformers models: grown checkpoints load and behave as expected."""

import pytest
import torch

from infigrow.config import DepthConfig, GrowConfig, WidthConfig
from infigrow.grow import grow

transformers = pytest.importorskip("transformers")

COMMON = dict(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2)
CONFIGS = {
    "qwen3": lambda: transformers.Qwen3Config(
        **COMMON, num_hidden_layers=4, intermediate_size=64, head_dim=8
    ),
    "qwen3_moe": lambda: transformers.Qwen3MoeConfig(
        **COMMON,
        num_hidden_layers=3,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        head_dim=8,
        norm_topk_prob=True,
        mlp_only_layers=[0],
    ),
    "deepseek_v3": lambda: transformers.DeepseekV3Config(
        **COMMON,
        num_hidden_layers=3,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        first_k_dense_replace=1,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        kv_lora_rank=16,
        q_lora_rank=None,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        intermediate_size=64,
    ),
}
MOE = ["qwen3_moe", "deepseek_v3"]


def _save(name, path):
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(CONFIGS[name]()).eval()
    if name == "deepseek_v3":  # non-zero biases so routing depends on them
        for layer in model.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.copy_(torch.randn(4) * 0.1)
    model.save_pretrained(path)
    return model


def _logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


@pytest.mark.parametrize("name", MOE)
def test_doubling_experts_with_zero_noise_preserves_outputs(name, tmp_path):
    source = _save(name, tmp_path / "src")
    width = WidthConfig(num_experts=8, noise=0.0, top_k=4)
    grow(GrowConfig(model=str(tmp_path / "src"), width=width), tmp_path / "out")
    grown = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "out").eval()

    ids = torch.randint(0, 64, (2, 12))
    torch.testing.assert_close(_logits(grown, ids), _logits(source, ids), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", ["qwen3", *MOE])
def test_identity_depth_preserves_outputs_and_stacking_loads(name, tmp_path):
    source = _save(name, tmp_path / "src")
    num_layers = source.config.num_hidden_layers
    ids = torch.randint(0, 64, (2, 12))

    grow(GrowConfig(model=str(tmp_path / "src"), depth=DepthConfig(((0, num_layers),))), tmp_path / "same")
    same = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "same").eval()
    torch.testing.assert_close(_logits(same, ids), _logits(source, ids))

    slices = ((0, num_layers), (1, num_layers))
    grow(GrowConfig(model=str(tmp_path / "src"), depth=DepthConfig(slices)), tmp_path / "deep")
    deep = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "deep").eval()
    assert deep.config.num_hidden_layers == 2 * num_layers - 1
    assert _logits(deep, ids).isfinite().all()
