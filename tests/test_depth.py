import json
from functools import partial

import pytest

from infigrow.config import DepthConfig, GrowConfig
from infigrow.grow import grow
from infigrow.io import LazyTensorLoader, TensorWriter


def _grow(src, out, slices):
    return grow(GrowConfig(model=str(src), depth=DepthConfig(slices)), out)


def test_dense_stack(dense_model, tmp_path, monkeypatch):
    monkeypatch.setattr("infigrow.grow.TensorWriter", partial(TensorWriter, max_shard_size=40_000))
    out = tmp_path / "out"
    record = _grow(dense_model, out, ((0, 3), (1, 4)))
    assert record["depth"]["layer_map"] == [0, 1, 2, 1, 2, 3]

    config = json.loads((out / "config.json").read_text())
    assert config["num_hidden_layers"] == 6
    assert config["layer_types"] == ["a", "b", "c", "b", "c", "d"]
    assert (out / "tokenizer.json").exists()
    assert (out / "model.safetensors.index.json").exists()
    assert not list(out.glob("*.part"))

    with LazyTensorLoader(dense_model) as src, LazyTensorLoader(out) as dst:
        assert dst.load("model.layers.3.mlp.up_proj.weight").equal(
            src.load("model.layers.1.mlp.up_proj.weight")
        )


def test_moe_depth_keeps_dense_first_and_moves_mtp(deepseek_model, tmp_path):
    out = tmp_path / "out"
    _grow(deepseek_model, out, ((0, 3), (1, 4)))
    config = json.loads((out / "config.json").read_text())
    assert config["num_hidden_layers"] == 6
    assert config["first_k_dense_replace"] == 1
    keys = LazyTensorLoader(out).keys()
    assert "model.layers.6.mlp.gate.weight" in keys  # MTP layer 4 -> 6
    assert not any(k.startswith("model.layers.7.") for k in keys)


def test_repeat_layers(dense_model, tmp_path):
    out = tmp_path / "out"
    record = grow(GrowConfig(model=str(dense_model), depth=DepthConfig(repeat_layers=2)), out)
    assert record["depth"]["layer_map"] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert json.loads((out / "config.json").read_text())["layer_types"] == list("aabbccdd")


def test_moe_repeat_layers_keeps_dense_first_and_moves_mtp(deepseek_model, tmp_path):
    out = tmp_path / "out"
    grow(GrowConfig(model=str(deepseek_model), depth=DepthConfig(repeat_layers=2)), out)
    config = json.loads((out / "config.json").read_text())
    assert (config["num_hidden_layers"], config["first_k_dense_replace"]) == (8, 2)
    assert "model.layers.8.mlp.gate.weight" in LazyTensorLoader(out).keys()  # MTP layer 4 -> 8


def test_moe_depth_rejects_dense_layer_after_moe(deepseek_model, tmp_path):
    with pytest.raises(ValueError, match="dense layers to come first"):
        _grow(deepseek_model, tmp_path / "out", ((1, 4), (0, 2)))


def test_layer_range_out_of_bounds(dense_model, tmp_path):
    with pytest.raises(ValueError, match="exceeds"):
        _grow(dense_model, tmp_path / "out", ((0, 5),))


def test_refuses_non_empty_out_dir(dense_model, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.safetensors").write_text("old")
    with pytest.raises(FileExistsError):
        _grow(dense_model, out, ((0, 4),))
