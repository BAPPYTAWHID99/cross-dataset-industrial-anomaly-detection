from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from classification import (
    classify_mahalanobis_from_embeddings,
    image_level_embeddings,
)
from dataset_loader import load_dataset
from feature_cache import load_or_compute_features
from feature_extraction import extract_dinov2_multilayer
from preprocessing import preprocess_baseline
from segmentation import (
    compact_patch_vectors,
    seg_patchcore_with_memory_bank,
)
from utils import calculate_metrics


BEST_PIPELINE = {
    "preprocessing": "baseline",
    "feature_extractor": "dinov2_multilayer",
    "segmentation": "patchcore",
    "classification": "mahalanobis",
}
IMAGE_SIZE = 256
FEATURE_LAYER_KEY = "blocks_3_7_11_grouped64"
MODEL_CACHE_KEY = "dinov2_multilayer"
FEATURE_CACHE_CHANNELS = 64
COMPACT_CHANNELS = 32
OUTPUT_CSV = "cross_dataset_results.csv"
PREPROCESSORS: dict[str, Callable] = {"baseline": preprocess_baseline}
FEATURE_EXTRACTORS: dict[str, Callable] = {
    "dinov2_multilayer": extract_dinov2_multilayer
}
SEGMENTERS: dict[str, Callable] = {
    "patchcore": seg_patchcore_with_memory_bank
}
CLASSIFIERS: dict[str, Callable] = {
    "mahalanobis": classify_mahalanobis_from_embeddings
}

DATASET_CONFIGS = (
    ("mvtec_ad", "MVTec AD", "train", "test", 15),
    ("mvtec_ad_2", "MVTec AD 2", "train", "test_public", 8),
    ("visa_extended", "VisA", "train", "test", 12),
)


def _category_indices(dataset) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(dataset.samples):
        grouped.setdefault(record.category, []).append(index)
    return grouped


def _cached_feature_chunk(
    dataset,
    sample_indices: list[int],
    dataset_name: str,
    split: str,
    category: str,
    chunk_index: int,
    *,
    batch_size: int,
    cache_dir: Path,
) -> torch.Tensor:
    start = chunk_index * batch_size
    indices = sample_indices[start:start + batch_size]
    cache_dataset_key = (
        f"{dataset_name}_{split}_{category}_chunk_{chunk_index:05d}"
    )

    def compute() -> torch.Tensor:
        samples = [dataset[index] for index in indices]
        batch = torch.stack([
            PREPROCESSORS[BEST_PIPELINE["preprocessing"]](sample["image"])
            for sample in samples
        ])
        with torch.inference_mode():
            features = FEATURE_EXTRACTORS[
                BEST_PIPELINE["feature_extractor"]
            ](batch, pretrained=True)
        if features.shape[1] != 1152:
            raise RuntimeError(
                "Expected three 384-channel DINOv2 layers before cache compaction."
            )
        features = features.reshape(
            features.shape[0],
            FEATURE_CACHE_CHANNELS,
            features.shape[1] // FEATURE_CACHE_CHANNELS,
            features.shape[2],
            features.shape[3],
        ).mean(dim=2)
        return features.detach().cpu().half()

    return load_or_compute_features(
        dataset=cache_dataset_key,
        preprocess=BEST_PIPELINE["preprocessing"],
        model=MODEL_CACHE_KEY,
        layer=FEATURE_LAYER_KEY,
        compute_fn=compute,
        cache_dir=cache_dir,
        half_precision=True,
    )


def _feature_chunks(
    dataset,
    sample_indices: list[int],
    dataset_name: str,
    split: str,
    category: str,
    *,
    batch_size: int,
    cache_dir: Path,
) -> Iterator[tuple[list[int], torch.Tensor]]:
    chunk_count = math.ceil(len(sample_indices) / batch_size)
    description = f"{dataset_name}/{split}/{category} features"
    for chunk_index in tqdm(range(chunk_count), desc=description, leave=False):
        start = chunk_index * batch_size
        chunk_indices = sample_indices[start:start + batch_size]
        features = _cached_feature_chunk(
            dataset,
            sample_indices,
            dataset_name,
            split,
            category,
            chunk_index,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        yield chunk_indices, features


def _build_test_targets(dataset) -> tuple[np.ndarray, np.ndarray]:
    labels = np.empty(len(dataset), dtype=np.int64)
    masks = np.zeros((len(dataset), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for index, record in enumerate(tqdm(
        dataset.samples, desc="Loading ground-truth masks", leave=False
    )):
        labels[index] = record.label
        if not record.label:
            continue
        if not record.mask_paths:
            raise FileNotFoundError(
                f"Anomalous sample has no ground-truth mask: {record.image_path}"
            )
        image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read test image: {record.image_path}")
        image_height, image_width = image.shape[:2]
        for mask_path in record.mask_paths:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise OSError(f"Could not read ground-truth mask: {mask_path}")
            if mask.shape != (image_height, image_width):
                mask = cv2.resize(
                    mask,
                    (image_width, image_height),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = cv2.resize(
                mask,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_NEAREST,
            )
            masks[index] = np.maximum(masks[index], mask > 0)
    return labels, masks


def _sampled_memory_bank(
    dataset,
    sample_indices: list[int],
    dataset_name: str,
    category: str,
    *,
    batch_size: int,
    max_memory_bank: int,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    chunk_count = math.ceil(len(sample_indices) / batch_size)
    per_chunk_budget = max(1, math.ceil(max_memory_bank / chunk_count))
    embedding_chunks: list[np.ndarray] = []
    memory_candidates: list[np.ndarray] = []

    for chunk_indices, features in _feature_chunks(
        dataset,
        sample_indices,
        dataset_name,
        "train",
        category,
        batch_size=batch_size,
        cache_dir=cache_dir,
    ):
        del chunk_indices
        embedding_chunks.append(image_level_embeddings(features))
        patch_vectors = compact_patch_vectors(
            features, compact_channels=COMPACT_CHANNELS
        )
        if patch_vectors.shape[0] > per_chunk_budget:
            selected = np.linspace(
                0,
                patch_vectors.shape[0] - 1,
                num=per_chunk_budget,
                dtype=np.int64,
            )
            patch_vectors = patch_vectors[selected]
        memory_candidates.append(patch_vectors)
        del features, patch_vectors

    if not embedding_chunks or not memory_candidates:
        raise ValueError(f"No normal training features found for {category}.")
    train_embeddings = np.concatenate(embedding_chunks, axis=0)
    memory_bank = np.concatenate(memory_candidates, axis=0)
    if memory_bank.shape[0] > max_memory_bank:
        selected = np.linspace(
            0, memory_bank.shape[0] - 1, num=max_memory_bank, dtype=np.int64
        )
        memory_bank = memory_bank[selected]
    return train_embeddings, memory_bank


def _evaluate_category(
    *,
    dataset,
    dataset_name: str,
    category: str,
    test_indices: list[int],
    train_embeddings: np.ndarray,
    memory_bank: np.ndarray,
    batch_size: int,
    cache_dir: Path,
    image_scores: np.ndarray,
    pixel_scores: np.ndarray,
) -> None:
    test_embedding_chunks = []
    for chunk_indices, features in _feature_chunks(
        dataset,
        test_indices,
        dataset_name,
        "test",
        category,
        batch_size=batch_size,
        cache_dir=cache_dir,
    ):
        test_embedding_chunks.append(image_level_embeddings(features))
        heatmaps = SEGMENTERS[BEST_PIPELINE["segmentation"]](
            memory_bank, features
        )
        resized_maps = F.interpolate(
            heatmaps.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        pixel_scores[chunk_indices] = resized_maps.cpu().numpy().astype(
            np.float16, copy=False
        )
        del features, heatmaps, resized_maps

    if not test_embedding_chunks:
        raise ValueError(f"No test features found for {category}.")
    test_embeddings = np.concatenate(test_embedding_chunks, axis=0)
    image_scores[test_indices] = CLASSIFIERS[BEST_PIPELINE["classification"]](
        train_embeddings, test_embeddings
    )


def _evaluate_dataset(
    dataset_name: str,
    display_name: str,
    train_split: str,
    test_split: str,
    expected_categories: int,
    *,
    project_root: Path,
    cache_dir: Path,
    batch_size: int,
    max_memory_bank: int,
) -> dict[str, float | str]:
    identity_transform: Callable = lambda image: image
    train_dataset = load_dataset(
        dataset_name,
        project_root=project_root,
        split=train_split,
        transform=identity_transform,
    )
    test_dataset = load_dataset(
        dataset_name,
        project_root=project_root,
        split=test_split,
        transform=identity_transform,
    )
    train_groups = _category_indices(train_dataset)
    test_groups = _category_indices(test_dataset)
    categories = sorted(train_groups)
    if len(categories) != expected_categories:
        raise RuntimeError(
            f"{display_name}: expected {expected_categories} categories, "
            f"found {len(categories)}."
        )
    if set(categories) != set(test_groups):
        raise RuntimeError(
            f"{display_name}: train/test category sets do not match."
        )

    labels, masks = _build_test_targets(test_dataset)
    image_scores = np.full(len(test_dataset), np.nan, dtype=np.float64)
    pixel_scores = np.full(
        (len(test_dataset), IMAGE_SIZE, IMAGE_SIZE), np.nan, dtype=np.float16
    )

    for category in tqdm(categories, desc=f"{display_name} categories"):
        train_indices = train_groups[category]
        test_indices = test_groups[category]
        train_embeddings, memory_bank = _sampled_memory_bank(
            train_dataset,
            train_indices,
            dataset_name,
            category,
            batch_size=batch_size,
            max_memory_bank=max_memory_bank,
            cache_dir=cache_dir,
        )
        _evaluate_category(
            dataset=test_dataset,
            dataset_name=dataset_name,
            category=category,
            test_indices=test_indices,
            train_embeddings=train_embeddings,
            memory_bank=memory_bank,
            batch_size=batch_size,
            cache_dir=cache_dir,
            image_scores=image_scores,
            pixel_scores=pixel_scores,
        )
        del train_embeddings, memory_bank
        gc.collect()

    if not np.isfinite(image_scores).all() or not np.isfinite(pixel_scores).all():
        raise RuntimeError(f"{display_name}: evaluation left unscored test samples.")
    metrics = calculate_metrics(labels, image_scores, masks, pixel_scores)
    print(
        f"{display_name}: {len(train_dataset)} train / {len(test_dataset)} test "
        f"images across {len(categories)} categories"
    )
    return {"Dataset": display_name, **metrics}


def run(
    project_root: Path,
    *,
    cache_dir: Path,
    batch_size: int,
    max_memory_bank: int,
) -> pd.DataFrame:
    project_root = project_root.resolve()
    cache_dir = (
        cache_dir.resolve()
        if cache_dir.is_absolute()
        else (project_root / cache_dir).resolve()
    )
    if batch_size <= 0 or max_memory_bank <= 0:
        raise ValueError("batch_size and max_memory_bank must be positive.")
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Frozen pipeline: {BEST_PIPELINE}")
    print(f"Feature cache: {cache_dir}")
    results = [
        _evaluate_dataset(
            dataset_name,
            display_name,
            train_split,
            test_split,
            category_count,
            project_root=project_root,
            cache_dir=cache_dir,
            batch_size=batch_size,
            max_memory_bank=max_memory_bank,
        )
        for dataset_name, display_name, train_split, test_split, category_count
        in DATASET_CONFIGS
    ]
    result_frame = pd.DataFrame(results, columns=[
        "Dataset", "image_auroc", "pixel_auroc", "au_pro"
    ]).rename(columns={
        "image_auroc": "Image_AUROC",
        "pixel_auroc": "Pixel_AUROC",
        "au_pro": "AU_PRO",
    })
    output_path = project_root / OUTPUT_CSV
    result_frame.to_csv(output_path, index=False)
    print(f"\nSaved cross-dataset metrics to {output_path}")
    print("\nCross-dataset results:")
    print(result_frame.to_string(index=False))

    baseline = result_frame.loc[result_frame["Dataset"] == "MVTec AD"].iloc[0]
    summary = result_frame.copy()
    summary["Image_AUROC_Drop"] = baseline["Image_AUROC"] - summary["Image_AUROC"]
    summary["Pixel_AUROC_Drop"] = baseline["Pixel_AUROC"] - summary["Pixel_AUROC"]
    summary["AU_PRO_Drop"] = baseline["AU_PRO"] - summary["AU_PRO"]
    print("\nPerformance drop vs MVTec AD (positive means lower performance):")
    print(summary[[
        "Dataset",
        "Image_AUROC_Drop",
        "Pixel_AUROC_Drop",
        "AU_PRO_Drop",
    ]].to_string(index=False))
    return result_frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen best pipeline on full external datasets."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-memory-bank", type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_memory_bank <= 0:
        parser.error("--batch-size and --max-memory-bank must be positive.")
    run(
        args.project_root,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        max_memory_bank=args.max_memory_bank,
    )


if __name__ == "__main__":
    main()
