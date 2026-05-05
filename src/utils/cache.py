import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch

from src.utils.io import ensure_parent


def get_output_dir(config: Dict[str, Any]) -> Path:
    metrics_path = Path(config["output"]["metrics_path"]).resolve()
    return metrics_path.parent


def get_cache_root(config: Dict[str, Any]) -> Path:
    cache_dir = config.get("output", {}).get("cache_dir")
    if cache_dir:
        return Path(cache_dir)
    return get_output_dir(config) / "cache"


def make_cache_key(prefix: str, payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def digest_index_like(values: Iterable[Any]) -> str:
    arr = np.asarray(list(values), dtype=np.int64)
    return hashlib.md5(arr.tobytes()).hexdigest()[:16]


def build_cache_path(config: Dict[str, Any], category: str, key: str, suffix: str) -> Path:
    return get_cache_root(config) / category / f"{key}{suffix}"


def _atomic_write_path(path: Path) -> Path:
    ensure_parent(str(path))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=f"{path.suffix}.tmp", dir=str(path.parent))
    os.close(fd)
    return Path(tmp_name)


def save_frame(df: pd.DataFrame, path: Path) -> None:
    tmp_path = _atomic_write_path(path)
    compression = "gzip" if str(path).endswith(".gz") else None
    try:
        df.to_csv(tmp_path, index=False, compression=compression)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_text_array(texts: Iterable[str], path: Path) -> None:
    tmp_path = _atomic_write_path(path)
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps(str(text), ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_text_array(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line.rstrip("\n")) for line in f]
    return np.asarray(rows, dtype=object)


def save_array_bundle(path: Path, **arrays: np.ndarray) -> None:
    tmp_path = _atomic_write_path(path)
    try:
        with tmp_path.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_array_bundle(path: Path) -> Dict[str, np.ndarray]:
    loaded = np.load(path, allow_pickle=False)
    return {k: loaded[k] for k in loaded.files}


def save_json_metadata(path: Path, data: Dict[str, Any]) -> None:
    tmp_path = _atomic_write_path(path)
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_json_metadata(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def default_checkpoint_path(config: Dict[str, Any]) -> Path:
    return Path(config["output"].get("checkpoint_path", str(Path(config["output"]["metrics_path"]).with_suffix(".pt"))))


def save_torch_checkpoint(model: torch.nn.Module, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
    tmp_path = _atomic_write_path(path)
    try:
        torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_torch_checkpoint(model: torch.nn.Module, path: Path, device: torch.device, logger=None) -> None:
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    current = model.state_dict()
    matched = {}
    skipped = []
    for name, tensor in state_dict.items():
        if name in current and current[name].shape == tensor.shape:
            matched[name] = tensor
        else:
            skipped.append(name)
    model.load_state_dict(matched, strict=False)
    if logger is not None:
        logger.info(
            "[init] loaded checkpoint=%s matched=%d skipped=%d",
            path,
            len(matched),
            len(skipped),
        )
