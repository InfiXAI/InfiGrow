# InfiGrow

Grow pretrained Hugging Face checkpoints into larger models:

- **Depth** (dense and MoE): stack layer ranges into a taller model.
- **Width** (MoE): add experts by copying existing ones with small noise
  ([arXiv:2510.08008](https://arxiv.org/abs/2510.08008), Sec. 3.2).

Conversion runs on CPU and streams tensor by tensor, so memory stays around one output shard.

## Install

```bash
pip install -r requirements.txt
```

## Usage

```bash
# depth: stack layers 0-21 and 5-26 (end exclusive) -> 44 layers
python -m infigrow /path/to/Moonlight-16B-A3B ./grown --depth 0:22,5:27

# depth: repeat every layer twice in place (0,0,1,1,...) -> 54 layers
python -m infigrow /path/to/Moonlight-16B-A3B ./grown --repeat-layers 2

# width: copy every expert once (64 -> 128) and double top-k
python -m infigrow /path/to/Moonlight-16B-A3B ./grown --width 128 --top-k 12

# width: copy the 16 lowest-router-bias experts per layer (64 -> 80)
python -m infigrow /path/to/Moonlight-16B-A3B ./grown --width 80 --selection lowest_bias

# width: copy the given experts in every MoE layer (64 -> 67)
python -m infigrow /path/to/Moonlight-16B-A3B ./grown --width 67 --expert-idx 3,17,42
```

Depth and width options can be combined in one run; see `python -m infigrow --help`.
Supported models: Llama, Qwen2, Qwen3, Qwen3-MoE, DeepSeek-V3 (incl. Moonlight) and InfiX-V1. Add a model
with one JSON file in `infigrow/models/`, or pass `--architecture my_model.json`.
