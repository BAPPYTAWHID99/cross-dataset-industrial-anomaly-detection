from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import torch


def _safe_key(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    if not cleaned:
        raise ValueError("Cache key components must not be empty.")
    return cleaned


def cache_path(
    dataset: str,
    preprocess: str,
    model: str,
    layer: str,
    cache_dir: str | Path = "cache",
) -> Path:
    filename = "_".join(
        _safe_key(item) for item in (dataset, preprocess, model, layer)
    ) + ".pt"
    return Path(cache_dir) / filename


def _to_half(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.half() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: _to_half(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_half(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_half(item) for item in value)
    return value


def load_or_compute_features(
    dataset: str,
    preprocess: str,
    model: str,
    layer: str,
    compute_fn: Callable[[], Any],
    *,
    cache_dir: str | Path = "cache",
    half_precision: bool = True,
) -> Any:
    """Load cached CPU features or compute and save them under the standard key."""
    path = cache_path(dataset, preprocess, model, layer, cache_dir)
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    features = compute_fn()
    if half_precision:
        features = _to_half(features)

    temporary_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(features, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return features
