from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from safetensors.torch import save_file

from infigrow.io.loader import INDEX_NAME, SINGLE_NAME

log = logging.getLogger(__name__)


class TensorWriter:
    """Writes tensors into size-capped safetensors shards plus the Hugging Face index.

    Shards are written as ``*.part`` files and renamed on :meth:`finalize`, once the shard
    count is known; leaving the context with an error removes them.
    """

    def __init__(self, out_dir: str | Path, max_shard_size: int = 5 * 10**9):
        self.out_dir = Path(out_dir)
        self.max_shard_size = max_shard_size
        self._shard: dict[str, torch.Tensor] = {}
        self._shard_size = 0
        self._storages: set[int] = set()
        self._parts: list[Path] = []
        self._shard_of: dict[str, int] = {}
        self._total_size = 0

    def save(self, key: str, tensor: torch.Tensor) -> None:
        size = tensor.numel() * tensor.element_size()
        if self._shard and self._shard_size + size > self.max_shard_size:
            self._flush()
        tensor = tensor.contiguous()
        if tensor.untyped_storage().data_ptr() in self._storages:
            tensor = tensor.clone()  # e.g. one source tensor written under two names
        self._storages.add(tensor.untyped_storage().data_ptr())
        self._shard[key] = tensor
        self._shard_size += size

    def _flush(self) -> None:
        if not self._shard:
            return
        part = self.out_dir / f"model-{len(self._parts) + 1:05d}.safetensors.part"
        save_file(self._shard, part, metadata={"format": "pt"})
        log.info("wrote shard %d (%.2f GB)", len(self._parts) + 1, self._shard_size / 1e9)
        for key in self._shard:
            self._shard_of[key] = len(self._parts)
        self._parts.append(part)
        self._total_size += self._shard_size
        self._shard, self._shard_size = {}, 0
        self._storages.clear()

    def finalize(self) -> None:
        self._flush()
        total = len(self._parts)
        if total == 0:
            raise ValueError("no tensors were written")
        if total == 1:
            names = [SINGLE_NAME]
        else:
            names = [f"model-{i:05d}-of-{total:05d}.safetensors" for i in range(1, total + 1)]
        for part, name in zip(self._parts, names, strict=True):
            part.rename(self.out_dir / name)
        if total > 1:
            index = {
                "metadata": {"total_size": self._total_size},
                "weight_map": {key: names[i] for key, i in self._shard_of.items()},
            }
            (self.out_dir / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")

    def __enter__(self) -> TensorWriter:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is None:
            self.finalize()
        else:
            for part in self._parts:
                part.unlink(missing_ok=True)
