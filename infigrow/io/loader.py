from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


class LazyTensorLoader:
    """Reads tensors on demand from a Hugging Face safetensors checkpoint directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if (self.path / INDEX_NAME).exists():
            self.weight_map = json.loads((self.path / INDEX_NAME).read_text())["weight_map"]
        elif (self.path / SINGLE_NAME).exists():
            with safe_open(self.path / SINGLE_NAME, framework="pt") as f:
                self.weight_map = dict.fromkeys(f.keys(), SINGLE_NAME)
        else:
            raise FileNotFoundError(f"no {SINGLE_NAME} or {INDEX_NAME} in {self.path}")
        self._handles = {}

    def keys(self) -> list[str]:
        return list(self.weight_map)

    def load(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(self.path / shard, framework="pt")
        return self._handles[shard].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> LazyTensorLoader:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
