"""Build depth and/or width growth, then stream the grown checkpoint to disk."""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from infigrow.architecture import ArchInfo, get_architecture
from infigrow.config import GrowConfig
from infigrow.depth import build_depth
from infigrow.io import LazyTensorLoader, TensorWriter
from infigrow.recipe import TensorSource
from infigrow.width import build_width

log = logging.getLogger(__name__)

MANIFEST_NAME = "infigrow.json"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".part")


def grow(config: GrowConfig, out_dir: str | Path) -> dict:
    """Grow ``config.model`` into ``out_dir`` and return the record of layer and expert maps."""
    src_dir = Path(config.model)
    src_config = read_config(src_dir)
    arch = get_architecture(src_config, config.architecture)
    with LazyTensorLoader(src_dir) as loader:
        target, new_config, record = _build(config, arch, loader, src_config)
        out = _prepare_out_dir(Path(out_dir), src_dir)
        keys = sorted(target.keys(), key=_natural_key)
        log.info("writing %d tensors to %s", len(keys), out)
        with TensorWriter(out) as writer:
            for key in keys:
                writer.save(key, target.load(key))

    _write_json(out / "config.json", new_config)
    _copy_hf_files(src_dir, out)
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(src_dir.resolve()),
        "config": asdict(config),
        "record": record,
    }
    _write_json(out / MANIFEST_NAME, manifest)
    return record


def read_config(model_dir: str | Path) -> dict:
    return json.loads((Path(model_dir) / "config.json").read_text())


def _build(
    config: GrowConfig, arch: ArchInfo, source: TensorSource, src_config: dict
) -> tuple[TensorSource, dict, dict]:
    hf_config, record = src_config, {}
    if config.depth is not None:
        build = build_depth(source, hf_config, arch, config.depth)
        source, hf_config, record["depth"] = build, build.config, build.record
    if config.width is not None:
        build = build_width(source, hf_config, arch, config.width)
        source, hf_config, record["width"] = build, build.config, build.record
    record["config_changes"] = {
        key: [src_config.get(key), value] for key, value in hf_config.items() if src_config.get(key) != value
    }
    return source, hf_config, record


def _prepare_out_dir(out: Path, src_dir: Path) -> Path:
    if out.resolve() == src_dir.resolve():
        raise ValueError("the output directory must differ from the source model")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _copy_hf_files(src_dir: Path, out: Path) -> None:
    """Copy the non-weight Hugging Face files: tokenizer, generation config, remote code, ..."""
    for path in sorted(src_dir.iterdir()):
        skip = (
            not path.is_file()
            or path.name.startswith(".")
            or path.name in ("config.json", MANIFEST_NAME)
            or path.name.endswith(_WEIGHT_SUFFIXES)
            or path.name.endswith(".index.json")
        )
        if not skip:
            shutil.copy2(path, out / path.name)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def _natural_key(key: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", key)]
