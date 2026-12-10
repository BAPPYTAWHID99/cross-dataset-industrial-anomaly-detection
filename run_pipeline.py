from __future__ import annotations

import argparse
import gc
from itertools import product
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from classification import (
    classify_ensemble,
    classify_knn,
    classify_mahalanobis,
    classify_student_teacher_score,
)
from dataset_loader import load_dataset
from feature_cache import load_or_compute_features
from feature_extraction import (
    extract_dinov2,
    extract_dinov2_multilayer,
    extract_resnet,
    extract_vit,
)
from preprocessing import (
    preprocess_baseline,
    preprocess_clahe,
    preprocess_dwt,
    preprocess_hybrid,
)
from segmentation import (
    seg_multiscale_fusion,
    seg_patchcore,
    seg_reconstruction,
    seg_student_teacher,
)
from utils import SUBSET_CATEGORIES, calculate_pixel_metrics


PREPROCESSORS: dict[str, Callable] = {
    "baseline": preprocess_baseline,
    "clahe": preprocess_clahe,
    "dwt": preprocess_dwt,
    "hybrid": preprocess_hybrid,
}
EXTRACTORS: dict[str, Callable] = {
    "resnet": extract_resnet,
    "vit": extract_vit,
    "dinov2": extract_dinov2,
    "dinov2_multilayer": extract_dinov2_multilayer,
}
SEGMENTERS: dict[str, Callable] = {
    "reconstruction": seg_reconstruction,
    "patchcore": seg_patchcore,
    "student_teacher": seg_student_teacher,
    "multiscale_fusion": seg_multiscale_fusion,
}
CLASSIFIERS = (
    "mahalanobis",
    "knn",
    "student_teacher_score",
    "ensemble",
)
EXPECTED_TRAIN_IMAGES = 809
EXPECTED_TEST_IMAGES = 360
OUTPUT_CSV = "pipeline_results_mvtec_ad.csv"


def _compute_features(
    dataset,
    preprocessor: Callable,
    extractor: Callable,
    *,
    batch_size: int,
    description: str,
) -> torch.Tensor:
    features = None
    starts = range(0, len(dataset), batch_size)
    for start in tqdm(starts, desc=description, leave=False):
        samples = [
            dataset[index]
            for index in range(start, min(start + batch_size, len(dataset)))
        ]
        image_batch = torch.stack([
            preprocessor(sample["image"]) for sample in samples
        ])
        with torch.inference_mode():
            batch_features = extractor(image_batch, pretrained=True)
        batch_features = batch_features.detach().cpu()
        if features is None:
            features = torch.empty(
                (len(dataset), *batch_features.shape[1:]), dtype=torch.float16
            )
        end = start + batch_features.shape[0]
        features[start:end].copy_(batch_features.to(dtype=torch.float16))
        del samples, image_batch, batch_features
    if features is None:
        raise ValueError(f"No images available for feature extraction: {description}")
    return features


def _cached_features(
    dataset,
    dataset_cache_name: str,
    preprocessor_name: str,
    model_name: str,
    layer_name: str,
    preprocessor: Callable,
    extractor: Callable,
    *,
    batch_size: int,
    cache_dir: Path,
) -> torch.Tensor:
    return load_or_compute_features(
        dataset=dataset_cache_name,
        preprocess=preprocessor_name,
        model=model_name,
        layer=layer_name,
        compute_fn=lambda: _compute_features(
            dataset,
            preprocessor,
            extractor,
            batch_size=batch_size,
            description=f"{dataset_cache_name}: {preprocessor_name}/{model_name}",
        ),
        cache_dir=cache_dir,
        half_precision=True,
    )


def _category_indices(dataset) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(dataset.samples):
        grouped.setdefault(record.category, []).append(index)
    return grouped


def _load_test_targets(dataset) -> tuple[np.ndarray, torch.Tensor]:
    labels = np.empty(len(dataset), dtype=np.int64)
    masks = torch.zeros((len(dataset), 256, 256), dtype=torch.uint8)
    for index in range(len(dataset)):
        sample = dataset[index]
        labels[index] = int(sample["label"])
        masks[index] = sample["mask"]
    return labels, masks


def _feature_pair_results(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    teacher_train_features: torch.Tensor,
    teacher_test_features: torch.Tensor,
    train_groups: dict[str, list[int]],
    test_groups: dict[str, list[int]],
    labels: np.ndarray,
    test_masks: torch.Tensor,
    *,
    max_memory_bank: int,
    progress_description: str,
) -> list[dict]:
    sample_count = test_features.shape[0]
    feature_height, feature_width = test_features.shape[-2:]
    native_maps = {
        name: torch.empty(
            (sample_count, feature_height, feature_width), dtype=torch.float32
        )
        for name in SEGMENTERS
    }
    has_separate_teacher = (
        teacher_train_features is not train_features
        or teacher_test_features is not test_features
    )
    image_scores = {
        (segmenter_name, classifier_name): np.full(sample_count, np.nan, dtype=np.float64)
        for segmenter_name, classifier_name in product(SEGMENTERS, CLASSIFIERS)
    }

    for category in SUBSET_CATEGORIES:
        train_indices = train_groups.get(category, [])
        test_indices = test_groups.get(category, [])
        if not train_indices or not test_indices:
            raise ValueError(f"Missing train or test samples for category '{category}'.")

        category_train = train_features[train_indices]
        category_test = test_features[test_indices]
        category_teacher_train = (
            teacher_train_features[train_indices] if has_separate_teacher else None
        )
        category_teacher_test = (
            teacher_test_features[test_indices] if has_separate_teacher else None
        )

        maps = {
            "reconstruction": seg_reconstruction(category_train, category_test),
            "patchcore": seg_patchcore(
                category_train,
                category_test,
                max_bank_size=max_memory_bank,
            ),
            "student_teacher": seg_student_teacher(
                category_train,
                category_test,
                teacher_train_features=category_teacher_train,
                teacher_test_features=category_teacher_test,
            ),
            "multiscale_fusion": seg_multiscale_fusion(
                category_train, category_test
            ),
        }
        mahalanobis_scores = classify_mahalanobis(category_train, category_test)
        knn_scores = classify_knn(category_train, category_test)
        reconstruction_scores = classify_student_teacher_score(
            maps["reconstruction"]
        )
        ensemble_scores = classify_ensemble(reconstruction_scores, knn_scores)

        for segmenter_name, anomaly_map in maps.items():
            native_maps[segmenter_name][test_indices] = anomaly_map
            image_scores[(segmenter_name, "mahalanobis")][test_indices] = (
                mahalanobis_scores
            )
            image_scores[(segmenter_name, "knn")][test_indices] = knn_scores
            image_scores[(segmenter_name, "student_teacher_score")][test_indices] = (
                classify_student_teacher_score(anomaly_map)
            )
            image_scores[(segmenter_name, "ensemble")][test_indices] = ensemble_scores

        del (
            category_train,
            category_test,
            category_teacher_train,
            category_teacher_test,
            maps,
        )

    pixel_metrics: dict[str, dict[str, float]] = {}
    target_size = tuple(test_masks.shape[-2:])
    for segmenter_name, anomaly_maps in native_maps.items():
        full_size_maps = F.interpolate(
            anomaly_maps.unsqueeze(1),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        pixel_metrics[segmenter_name] = calculate_pixel_metrics(
            test_masks, full_size_maps
        )
        del full_size_maps

    rows = []
    combinations = list(product(SEGMENTERS, CLASSIFIERS))
    for segmenter_name, classifier_name in tqdm(
        combinations, total=16, desc=progress_description, leave=False
    ):
        scores = image_scores[(segmenter_name, classifier_name)]
        if not np.isfinite(scores).all():
            raise ValueError(
                f"Non-finite image scores for {segmenter_name}/{classifier_name}."
            )
        rows.append({
            "Segmentation": segmenter_name,
            "Classification": classifier_name,
            "Image_AUROC": float(roc_auc_score(labels, scores)),
            "Pixel_AUROC": pixel_metrics[segmenter_name]["pixel_auroc"],
            "AU_PRO": pixel_metrics[segmenter_name]["au_pro"],
        })
    return rows


def run(
    project_root: Path,
    *,
    cache_dir: Path,
    batch_size: int,
    max_memory_bank: int,
) -> pd.DataFrame:
    project_root = project_root.resolve()
    cache_dir = cache_dir.resolve()
    raw_image_transform = lambda image: image
    train_dataset = load_dataset(
        "mvtec_ad",
        project_root=project_root,
        split="train",
        subset=True,
        transform=raw_image_transform,
    )
    test_dataset = load_dataset(
        "mvtec_ad",
        project_root=project_root,
        split="test",
        subset=True,
        transform=raw_image_transform,
    )
    if len(train_dataset) != EXPECTED_TRAIN_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_IMAGES} normal training images in "
            f"{SUBSET_CATEGORIES}, found {len(train_dataset)}."
        )
    if len(test_dataset) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_IMAGES} test images in "
            f"{SUBSET_CATEGORIES}, found {len(test_dataset)}."
        )

    labels, test_masks = _load_test_targets(test_dataset)
    train_groups = _category_indices(train_dataset)
    test_groups = _category_indices(test_dataset)
    rows: list[dict] = []
    feature_combinations = list(product(PREPROCESSORS.items(), EXTRACTORS.items()))

    for (preprocess_name, preprocessor), (extractor_name, extractor) in tqdm(
        feature_combinations,
        total=16,
        desc="Preprocessing / feature extraction",
    ):
        model_layer = (
            "blocks_3_7_11"
            if extractor_name == "dinov2_multilayer"
            else "final"
        )
        train_features = _cached_features(
            train_dataset,
            "mvtec_ad_subset_train",
            preprocess_name,
            extractor_name,
            model_layer,
            preprocessor,
            extractor,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        test_features = _cached_features(
            test_dataset,
            "mvtec_ad_subset_test",
            preprocess_name,
            extractor_name,
            model_layer,
            preprocessor,
            extractor,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )

        if extractor_name == "dinov2_multilayer":
            teacher_train_features = train_features
            teacher_test_features = test_features
        else:
            teacher_train_features = _cached_features(
                train_dataset,
                "mvtec_ad_subset_train",
                preprocess_name,
                "dinov2_multilayer",
                "blocks_3_7_11",
                preprocessor,
                extract_dinov2_multilayer,
                batch_size=batch_size,
                cache_dir=cache_dir,
            )
            teacher_test_features = _cached_features(
                test_dataset,
                "mvtec_ad_subset_test",
                preprocess_name,
                "dinov2_multilayer",
                "blocks_3_7_11",
                preprocessor,
                extract_dinov2_multilayer,
                batch_size=batch_size,
                cache_dir=cache_dir,
            )

        pair_rows = _feature_pair_results(
            train_features,
            test_features,
            teacher_train_features,
            teacher_test_features,
            train_groups,
            test_groups,
            labels,
            test_masks,
            max_memory_bank=max_memory_bank,
            progress_description=f"{preprocess_name}/{extractor_name}: seg/class",
        )
        for row in pair_rows:
            row["Preprocessing"] = preprocess_name
            row["Feature_Extractor"] = extractor_name
        rows.extend(pair_rows)

        del (
            train_features,
            test_features,
            teacher_train_features,
            teacher_test_features,
            pair_rows,
        )
        gc.collect()

    result = pd.DataFrame(rows, columns=[
        "Preprocessing",
        "Feature_Extractor",
        "Segmentation",
        "Classification",
        "Image_AUROC",
        "Pixel_AUROC",
        "AU_PRO",
    ])
    output_path = project_root / OUTPUT_CSV
    result.to_csv(output_path, index=False)
    print(f"\nSaved {len(result)} combinations to {output_path}")
    print("\nTop 5 by Image AUROC:")
    print(
        result.sort_values(
            ["Image_AUROC", "AU_PRO"], ascending=False
        ).head(5).to_string(index=False)
    )
    print("\nTop 5 by AU-PRO:")
    print(
        result.sort_values(
            ["AU_PRO", "Image_AUROC"], ascending=False
        ).head(5).to_string(index=False)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CPU-oriented 4x4x4x4 MVTec AD subset grid."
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
