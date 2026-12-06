import pytest

from infigrow.config import DepthConfig, GrowConfig, WidthConfig, parse_expert_idx, parse_layer_ranges


def test_parse_layer_ranges():
    assert parse_layer_ranges("0:22,5:27") == ((0, 22), (5, 27))
    assert parse_layer_ranges(" 0 : 4 ") == ((0, 4),)
    for bad in ("0-22", "0:22,", "a:b"):
        with pytest.raises(ValueError):
            parse_layer_ranges(bad)


def test_parse_expert_idx():
    assert parse_expert_idx("3, 17,42") == (3, 17, 42)
    for bad in ("", "3,", "a", "-1"):
        with pytest.raises(ValueError):
            parse_expert_idx(bad)


@pytest.mark.parametrize(
    "build",
    [
        lambda: GrowConfig(model="m"),
        lambda: DepthConfig(()),
        lambda: DepthConfig(((3, 1),)),
        lambda: DepthConfig(),
        lambda: DepthConfig(((0, 2),), repeat_layers=2),
        lambda: DepthConfig(repeat_layers=1),
        lambda: WidthConfig(num_experts=8, selection="random"),
        lambda: WidthConfig(num_experts=0),
        lambda: WidthConfig(num_experts=8, selection="expert_idx"),
        lambda: WidthConfig(num_experts=8, expert_idx=(1, 2)),
    ],
)
def test_invalid(build):
    with pytest.raises(ValueError):
        build()
