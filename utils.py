from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from scipy import ndimage


CPU_THREADS = 12
torch.set_num_threads(CPU_THREADS)


SUBSET_CATEGORIES = ("bottle", "carpet", "screw")


class SubsetDataset(torch.utils.data.Dataset):
    """Category-filtering wrapper; expects samples to expose a category field."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        categories: Sequence[str] = SUBSET_CATEGORIES,
    ) -> None:
        samples = getattr(dataset, "samples", None)
        if samples is None:
            raise TypeError("SubsetDataset requires a dataset with a 'samples' index.")
        allowed = set(categories)
        self.dataset = dataset
        self.indices = [
            index
            for index, sample in enumerate(samples)
            if getattr(sample, "category", None) in allowed
        ]
        self.samples = [samples[index] for index in self.indices]
        self.categories = tuple(categories)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        return self.dataset[self.indices[index]]


def _as_numpy(value: torch.Tensor | np.ndarray | Sequence) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Sequence):
        arrays = [_as_numpy(item) for item in value]
        return np.stack(arrays)
    return np.asarray(value)


def calculate_metrics(
    image_labels: torch.Tensor | np.ndarray | Sequence,
    image_scores: torch.Tensor | np.ndarray | Sequence,
    pixel_masks: torch.Tensor | np.ndarray | Sequence,
    pixel_scores: torch.Tensor | np.ndarray | Sequence,
    *,
    pro_fpr_limit: float = 0.30,
    pro_thresholds: int = 200,
) -> dict[str, float]:
    """Calculate image AUROC, pixel AUROC, and AU-PRO (integrated to FPR limit)."""
    labels = _as_numpy(image_labels).reshape(-1).astype(np.int64)
    scores = _as_numpy(image_scores).reshape(-1).astype(np.float64)
    if labels.size != scores.size or labels.size != len(pixel_masks):
        raise ValueError("Image labels, image scores, and pixel maps must have equal N.")
    if not np.isfinite(scores).all():
        raise ValueError("Image scores must contain only finite values.")
    if np.unique(labels).size != 2:
        raise ValueError("Image-level AUROC requires both normal and anomalous images.")
    image_auroc = float(roc_auc_score(labels, scores))
    pixel_metrics = calculate_pixel_metrics(
        pixel_masks,
        pixel_scores,
        pro_fpr_limit=pro_fpr_limit,
        pro_thresholds=pro_thresholds,
    )
    return {"image_auroc": image_auroc, **pixel_metrics}


def calculate_pixel_metrics(
    pixel_masks: torch.Tensor | np.ndarray | Sequence,
    pixel_scores: torch.Tensor | np.ndarray | Sequence,
    *,
    pro_fpr_limit: float = 0.30,
    pro_thresholds: int = 200,
) -> dict[str, float]:
    """Calculate pixel AUROC and AU-PRO independently of image-level scores."""
    masks = _as_numpy(pixel_masks)
    maps = _as_numpy(pixel_scores)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if maps.ndim == 4 and maps.shape[1] == 1:
        maps = maps[:, 0]
    if masks.ndim != 3 or maps.ndim != 3 or masks.shape != maps.shape:
        raise ValueError(
            "pixel_masks and pixel_scores must have matching [N, H, W] shapes "
            "(or [N, 1, H, W])."
        )
    if not np.isfinite(maps).all():
        raise ValueError("Pixel scores must contain only finite values.")
    if pro_thresholds <= 0:
        raise ValueError("PRO threshold count must be positive.")
    if not 0 < pro_fpr_limit <= 1:
        raise ValueError("pro_fpr_limit must be in the interval (0, 1].")
    flat_masks = masks.astype(bool).reshape(-1)
    if np.unique(flat_masks).size != 2:
        raise ValueError("Pixel-level AUROC requires both normal and anomalous pixels.")
    pixel_auroc = float(
        roc_auc_score(flat_masks, maps.reshape(-1).astype(np.float32, copy=False))
    )

    try:
        from pyaupro import PerRegionOverlap, auc_compute
    except ImportError as exc:
        raise ImportError(
            "AU-PRO calculation requires pyaupro; install it with "
            "'python -m pip install pyaupro'."
        ) from exc

    metric = PerRegionOverlap(thresholds=pro_thresholds)
    map_min = float(maps.min())
    map_span = float(maps.max()) - map_min
    pro_maps = (
        (maps.astype(np.float32, copy=False) - map_min) / map_span
        if map_span > 0
        else np.zeros_like(maps, dtype=np.float32)
    )
    thresholds = metric.thresholds.cpu().numpy()

    negative_scores = np.sort(pro_maps[~masks.astype(bool)])
    false_positive_rate = (
        negative_scores.size
        - np.searchsorted(negative_scores, thresholds, side="left")
    ) / negative_scores.size

    pro_total = np.zeros(thresholds.shape, dtype=np.float64)
    region_count = 0
    connectivity = np.ones((3, 3), dtype=np.uint8)
    for image_mask, image_scores in zip(masks, pro_maps):
        components, count = ndimage.label(image_mask.astype(bool), structure=connectivity)
        for component_id in range(1, count + 1):
            region_scores = np.sort(image_scores[components == component_id])
            if region_scores.size == 0:
                continue
            pro_total += (
                region_scores.size
                - np.searchsorted(region_scores, thresholds, side="left")
            ) / region_scores.size
            region_count += 1
    if region_count == 0:
        raise ValueError("AU-PRO requires at least one connected anomaly region.")
    per_region_overlap = pro_total / region_count
    fpr = torch.from_numpy(false_positive_rate.astype(np.float32))
    pro = torch.from_numpy(per_region_overlap.astype(np.float32))
    au_pro = float(auc_compute(fpr, pro, limit=pro_fpr_limit, reorder=True).item())
    au_pro = float(np.clip(au_pro, 0.0, 1.0))
    return {
        "pixel_auroc": pixel_auroc,
        "au_pro": au_pro,
    }
