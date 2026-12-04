import argparse
import logging

from infigrow.config import DepthConfig, GrowConfig, WidthConfig, parse_expert_idx, parse_layer_ranges
from infigrow.grow import grow

parser = argparse.ArgumentParser(
    prog="python -m infigrow", description="Grow a Hugging Face checkpoint.", allow_abbrev=False
)
parser.add_argument("model", help="source checkpoint directory")
parser.add_argument("out_dir", help="where to write the grown model")
parser.add_argument(
    "--depth", metavar="RANGES", help="stack source layer ranges, e.g. 0:22,5:27 (end exclusive)"
)
parser.add_argument(
    "--repeat-layers", metavar="K", type=int, help="repeat every source layer K times in place (0,0,1,1,...)"
)
parser.add_argument(
    "--width", metavar="NUM_EXPERTS", type=int, help="grow every MoE layer to this many routed experts"
)
parser.add_argument("--selection", choices=("all", "lowest_bias"), help="experts to copy (default: all)")
parser.add_argument(
    "--expert-idx", metavar="IDX", help="copy these source experts in every MoE layer, e.g. 3,17,42"
)
parser.add_argument("--noise", type=float, help="noise std relative to each copied tensor (default: 0.01)")
parser.add_argument("--top-k", type=int, help="new experts per token (default: unchanged)")
parser.add_argument("--seed", type=int, help="noise seed (default: 0)")
parser.add_argument("--architecture", metavar="JSON", help="architecture definition for an unlisted model")
args = parser.parse_args()

width_options = {
    name: getattr(args, name)
    for name in ("selection", "noise", "top_k", "seed")
    if getattr(args, name) is not None
}
if args.expert_idx is not None:
    if args.selection is not None:
        parser.error("--expert-idx cannot be combined with --selection")
    width_options |= {"selection": "expert_idx", "expert_idx": parse_expert_idx(args.expert_idx)}
if args.depth and args.repeat_layers is not None:
    parser.error("--depth cannot be combined with --repeat-layers")
if width_options and args.width is None:
    parser.error("width options need --width")
depth = None
if args.depth:
    depth = DepthConfig(parse_layer_ranges(args.depth))
elif args.repeat_layers is not None:
    depth = DepthConfig(repeat_layers=args.repeat_layers)
config = GrowConfig(
    model=args.model,
    depth=depth,
    width=WidthConfig(args.width, **width_options) if args.width else None,
    architecture=args.architecture,
)
logging.basicConfig(level=logging.INFO, format="%(message)s")
grow(config, args.out_dir)
