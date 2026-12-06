<div align="center">

# InfiGrow

[![arXiv](https://img.shields.io/badge/arXiv-2611.41324-b31b1b)](https://arxiv.org/abs/2611.41324)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-InfiX--OpenGrowth-e05d2a)](https://huggingface.co/datasets/InfiX-ai/InfiX-OpenGrowth)
[![License](https://img.shields.io/badge/License-Apache--2.0-5fa82a)](https://www.apache.org/licenses/LICENSE-2.0)

[Highlights](#highlights) · [Introduction](#introduction) · [Results](#results) · [Open Data](#open-data) · [Quick Start](#quick-start) · [Citation](#citation)

</div>

## Highlights

- **InfiX-V1, grown four times in depth and width:** [InfiX-V1-Base](https://huggingface.co/InfiX-ai/InfiX-V1-base)
  surpasses DeepSeek-V4-Flash-Base and MiMo-V2.5-Base in pre-training, and after post-training InfiX-V1 surpasses
  DeepSeek-V4-Flash (0731) and GLM-5.3 Flash.
- **One depth growth saves about 20% compute:** at equal total compute, one stacking step shifts the whole loss
  frontier down, and gives the largest benchmark gain (+4.8 average points on a 16B-A3B MoE, vs. +0.7 for width).
  Width and depth are also complementary: width growth first gives +0.9 average points over the no-growth model,
  and a later depth growth adds a further +3.5 on top of it.
- **Open growth data:** we release [InfiX-OpenGrowth](https://huggingface.co/datasets/InfiX-ai/InfiX-OpenGrowth),
  high-quality pre-training data for model-growth experiments.

## Introduction

Neural scaling laws ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361);
[Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) tell us two things at once. For a fixed model size, more
data gives diminishing returns: the loss approaches a floor set by the model's capacity, so each additional token
improves it less than the one before. At the same time, the compute-optimal model size keeps growing with compute:
the more compute a training run has spent, the larger the model that would make the best use of it. Put together,
a model trained at one fixed size is compute-optimal at only one moment of its run. Early in training it is larger
than it needs to be: we pay for every parameter in every step while most of that capacity is not yet useful, and a
smaller model would reach the same loss for less compute. Late in training it is smaller than it should be: the
model approaches its capacity floor, its loss curve flattens, and further tokens buy less and less. Human learning
does not work like that: the brain keeps growing from infancy to adulthood, and what we learn gets harder along
the way, so capacity and difficulty rise together.

InfiGrow instead **grows the model as it learns**: train the current model until its gains begin to slow, grow it,
and continue training the larger model. A model can grow in two directions:

- **Depth** adds layers, which mainly adds **reasoning capacity**.
- **Width** adds routed experts or activated experts (top-k), which mainly adds **knowledge capacity**.

![Growth methods](assets/upscale_methods.png)

*Growth methods. Top left: stacking (`--depth`). Top right: interposition (`--repeat-layers`).
Bottom left: hot-expert expansion (`--selection lowest_bias` / `--expert-idx`). Bottom right: top-k increase (`--top-k`).*

## Results

These results come from the InfiX-V1 technical report ([arXiv:2611.41324](https://arxiv.org/abs/2611.41324)).

### Depth growth saves about 20% compute

MoE models trained from scratch at their final size (grey) vs. shallower models grown by stacking to the same
size (orange), at equal total compute (the compute before growth is counted):

![Depth growth law](assets/upscale_law_depth_4k.png)

A single depth growth shifts the whole loss frontier down and reaches the same loss with **about 20% less compute**.

### Width growth

Width growth of a 16B-A3B MoE (27 layers, 64 routed experts, top-6). Left: raising top-k from 6 to 8, 10 and 12.
Right: expanding routed experts from 64 to 80 and 128 at fixed top-k.

![Width growth loss](assets/upscale_width_loss.png)

- **Raising top-k** lowers the loss right away, but with diminishing returns.
- **Adding experts** helps more the more are added, but only after long training.

### Depth vs. width

Average score over 11 benchmarks vs. training compute, grown from the same 16B-A3B checkpoint. Left: width growth
followed by depth growth. Right: width growth (top-k 6→8, experts 64→72) vs. depth growth. Stars mark the growth points.

![Depth vs. width](assets/upscale_bench_combined.png)

- **Depth beats width:** +4.8 points for depth vs. +0.7 for width from the same checkpoint.
- **They are complementary:** width first gives +0.9, and a later depth growth adds a further +3.5.

### Practical tips

- **Start short and fat:** a deep starting model is much harder to converge after depth growth.
- **Prefer stacking for hybrid attention:** interposition breaks the SWA/full-attention interleaving.
- **Re-warm the learning rate** for about 100 steps after a growth.
- **Raise top-k in small steps**, and leave plenty of training after adding experts.

## Open Data

We also open-source high-quality pre-training data for model-growth experiments:
[InfiX-OpenGrowth](https://huggingface.co/datasets/InfiX-ai/InfiX-OpenGrowth) on Hugging Face.

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Usage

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

## Citation

```bibtex
@misc{infixv1,
  title         = {InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence},
  author        = {{InfiX AI}},
  year          = {2026},
  eprint        = {2611.41324},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.41324}
}
```
