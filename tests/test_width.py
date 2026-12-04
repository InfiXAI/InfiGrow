import json

import pytest

from infigrow.config import GrowConfig, WidthConfig
from infigrow.grow import grow
from infigrow.io import LazyTensorLoader


def _grow(src, out, width, depth=None, architecture=None):
    config = GrowConfig(model=str(src), width=width, depth=depth, architecture=architecture)
    return grow(config, out)


def test_double_all_experts(deepseek_model, tmp_path):
    out = tmp_path / "out"
    record = _grow(deepseek_model, out, WidthConfig(num_experts=8, top_k=4))
    assert record["width"]["twins"]["1"] == [0, 1, 2, 3]
    assert set(record["width"]["twins"]) == {"1", "2", "3", "4"}  # incl. the MTP layer

    config = json.loads((out / "config.json").read_text())
    assert (config["n_routed_experts"], config["num_experts_per_tok"]) == (8, 4)
    with LazyTensorLoader(deepseek_model) as src, LazyTensorLoader(out) as dst:
        bias = dst.load("model.layers.2.mlp.gate.e_score_correction_bias")
        assert bias.equal(src.load("model.layers.2.mlp.gate.e_score_correction_bias").repeat(2))
        assert dst.load("model.layers.2.mlp.gate.weight").shape == (8, 64)
        original = src.load("model.layers.2.mlp.experts.1.up_proj.weight")
        assert dst.load("model.layers.2.mlp.experts.1.up_proj.weight").equal(original)
        assert not dst.load("model.layers.2.mlp.experts.5.up_proj.weight").equal(original)


def test_all_twice(deepseek_model, tmp_path):
    record = _grow(deepseek_model, tmp_path / "out", WidthConfig(num_experts=12, top_k=6))
    assert record["width"]["twins"]["1"] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_lowest_bias(deepseek_model, tmp_path):
    record = _grow(deepseek_model, tmp_path / "out", WidthConfig(num_experts=6, selection="lowest_bias"))
    assert record["width"]["twins"]["1"] == [3, 1]  # biases [0.3, -0.2, 0.1, -0.5]


def test_lowest_bias_repeats(deepseek_model, tmp_path):
    record = _grow(deepseek_model, tmp_path / "out", WidthConfig(num_experts=10, selection="lowest_bias"))
    assert record["width"]["twins"]["1"] == [3, 1, 2, 0, 3, 1]


def test_expert_idx(deepseek_model, tmp_path):
    out = tmp_path / "out"
    width = WidthConfig(num_experts=7, selection="expert_idx", expert_idx=(2, 0, 2), noise=0.0)
    record = _grow(deepseek_model, out, width)
    assert all(twin == [2, 0, 2] for twin in record["width"]["twins"].values())
    with LazyTensorLoader(out) as dst:
        router = dst.load("model.layers.1.mlp.gate.weight")
        assert router[4:].equal(router[[2, 0, 2]])
        assert dst.load("model.layers.1.mlp.experts.6.up_proj.weight").equal(
            dst.load("model.layers.1.mlp.experts.2.up_proj.weight")
        )


def test_zero_noise_is_exact_copy(deepseek_model, tmp_path):
    out = tmp_path / "out"
    _grow(deepseek_model, out, WidthConfig(num_experts=8, noise=0.0))
    with LazyTensorLoader(out) as dst:
        router = dst.load("model.layers.1.mlp.gate.weight")
        assert router[4:].equal(router[:4])


def test_noise_is_reproducible(deepseek_model, tmp_path):
    for name in ("a", "b"):
        _grow(deepseek_model, tmp_path / name, WidthConfig(num_experts=8, seed=7))
    with LazyTensorLoader(tmp_path / "a") as a, LazyTensorLoader(tmp_path / "b") as b:
        assert all(a.load(k).equal(b.load(k)) for k in a.keys())


def test_fused_experts(fused_model, tmp_path):
    path, arch = fused_model
    out = tmp_path / "out"
    _grow(path, out, WidthConfig(num_experts=8, top_k=4), architecture=str(arch))
    with LazyTensorLoader(out) as dst:
        assert dst.load("model.layers.0.mlp.experts.gate_up_proj").shape == (8, 64, 32)


@pytest.mark.parametrize(
    "width, message",
    [
        (WidthConfig(num_experts=4), "must exceed"),
        (WidthConfig(num_experts=6), "multiple of 4"),
        (WidthConfig(num_experts=6, selection="expert_idx", expert_idx=(1,)), "must list 2"),
        (WidthConfig(num_experts=6, selection="expert_idx", expert_idx=(1, 4)), r"in \[0, 4\)"),
    ],
)
def test_invalid_width(deepseek_model, tmp_path, width, message):
    with pytest.raises(ValueError, match=message):
        _grow(deepseek_model, tmp_path / "out", width)


def test_rejects_grouped_routing(deepseek_model, tmp_path):
    config = json.loads((deepseek_model / "config.json").read_text())
    (deepseek_model / "config.json").write_text(json.dumps(config | {"n_group": 2}))
    with pytest.raises(ValueError, match="grouped routing"):
        _grow(deepseek_model, tmp_path / "out", WidthConfig(num_experts=8))
