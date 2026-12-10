from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch.nn.functional as F
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from classification import (
    classify_mahalanobis_from_embeddings,
    image_level_embeddings,
)
from dataset_loader import load_dataset
from evaluate_external import _feature_chunks, _sampled_memory_bank
from segmentation import seg_patchcore_with_memory_bank


RESULTS_CSV = "cross_dataset_results.csv"
BAR_CHART_FILE = "performance_drop_bar_chart.png"
QUALITATIVE_FILE = "mvtec_ad2_qualitative_results.png"
REPORT_FILE = "final_report.md"
IMAGE_SIZE = 256
BATCH_SIZE = 4
MAX_MEMORY_BANK = 1024
QUALITATIVE_SAMPLES = {
    "can": ("000_underexposed.png", "underexposed metal can"),
    "fabric": ("000_regular.png", "fabric texture anomaly"),
    "vial": ("000_regular.png", "transparent vial"),
}


def _read_results(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Cross-dataset results not found: {csv_path}. "
            "Run evaluate_external.py first."
        )
    results = pd.read_csv(csv_path)
    required = {"Dataset", "Image_AUROC", "Pixel_AUROC", "AU_PRO"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Results CSV is missing columns: {sorted(missing)}")
    if results[list(required)].isna().any().any():
        raise ValueError("Cross-dataset results contain missing metric values.")
    expected_order = ["MVTec AD", "MVTec AD 2", "VisA"]
    available = set(results["Dataset"])
    if available != set(expected_order):
        raise ValueError(
            f"Expected dataset rows {expected_order}; found {sorted(available)}."
        )
    return results.set_index("Dataset").loc[expected_order].reset_index()


def _plot_performance(results: pd.DataFrame, output_path: Path) -> None:
    datasets = results["Dataset"].tolist()
    metric_columns = (
        ("Image_AUROC", "Image AUROC"),
        ("Pixel_AUROC", "Pixel AUROC"),
        ("AU_PRO", "AU-PRO"),
    )
    x_positions = np.arange(len(datasets))
    bar_width = 0.24
    figure, axis = plt.subplots(figsize=(10.5, 6.0))

    for metric_index, (column, label) in enumerate(metric_columns):
        positions = x_positions + (metric_index - 1) * bar_width
        bars = axis.bar(
            positions,
            results[column].to_numpy(dtype=float),
            width=bar_width,
            label=label,
        )
        for bar in bars:
            value = bar.get_height()
            axis.annotate(
                f"{value:.4f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis.axhline(
        0.5,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Image AUROC random chance",
    )
    axis.set_title("Frozen Pipeline Performance: The MVTec AD 2 Collapse")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.10)
    axis.set_xticks(x_positions, datasets)
    axis.grid(axis="y", alpha=0.25, linewidth=0.7)
    axis.legend(frameon=False, ncol=2, loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _find_anomaly_index(dataset, filename: str) -> int:
    for index, record in enumerate(dataset.samples):
        if record.label == 1 and record.image_path.name == filename:
            if not record.mask_paths:
                raise FileNotFoundError(
                    f"Selected anomaly has no ground-truth mask: {record.image_path}"
                )
            return index
    raise FileNotFoundError(
        f"Could not find anomalous image '{filename}' in the requested category."
    )


def _evaluate_qualitative_category(
    category: str,
    filename: str,
    scenario: str,
    *,
    project_root: Path,
    cache_dir: Path,
) -> dict:
    identity_transform = lambda image: image
    train_dataset = load_dataset(
        "mvtec_ad_2",
        project_root=project_root,
        split="train",
        category=category,
        transform=identity_transform,
    )
    test_dataset = load_dataset(
        "mvtec_ad_2",
        project_root=project_root,
        split="test_public",
        category=category,
        transform=identity_transform,
    )
    selected_index = _find_anomaly_index(test_dataset, filename)
    train_indices = list(range(len(train_dataset)))
    test_indices = list(range(len(test_dataset)))
    train_embeddings, memory_bank = _sampled_memory_bank(
        train_dataset,
        train_indices,
        "mvtec_ad_2",
        category,
        batch_size=BATCH_SIZE,
        max_memory_bank=MAX_MEMORY_BANK,
        cache_dir=cache_dir,
    )

    test_embeddings = np.empty((len(test_dataset), 64), dtype=np.float32)
    selected_map = None
    for chunk_indices, features in _feature_chunks(
        test_dataset,
        test_indices,
        "mvtec_ad_2",
        "test",
        category,
        batch_size=BATCH_SIZE,
        cache_dir=cache_dir,
    ):
        test_embeddings[chunk_indices] = image_level_embeddings(features)
        if selected_index in chunk_indices:
            local_position = chunk_indices.index(selected_index)
            heatmap = seg_patchcore_with_memory_bank(memory_bank, features)
            selected_map = heatmap[local_position].unsqueeze(0).unsqueeze(0)
            selected_map = F.interpolate(
                selected_map,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu().numpy()

    if selected_map is None:
        raise RuntimeError(f"Failed to generate a heatmap for {category}/{filename}.")
    image_scores = classify_mahalanobis_from_embeddings(
        train_embeddings, test_embeddings
    )
    labels = np.asarray(
        [record.label for record in test_dataset.samples], dtype=np.int64
    )
    category_auc = float(roc_auc_score(labels, image_scores))
    selected_sample = test_dataset[selected_index]
    original_image = np.asarray(selected_sample["image"])
    if original_image.ndim != 3 or original_image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image for {category}/{filename}.")
    original_image = np.asarray(
        Image.fromarray(original_image).resize(
            (IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR
        )
    )
    ground_truth = selected_sample["mask"].numpy().astype(bool)
    heatmap_min = float(selected_map.min())
    heatmap_span = float(selected_map.max()) - heatmap_min
    normalized_heatmap = (
        (selected_map - heatmap_min) / heatmap_span
        if heatmap_span > 0
        else np.zeros_like(selected_map)
    )
    return {
        "category": category,
        "filename": filename,
        "scenario": scenario,
        "image": original_image,
        "mask": ground_truth,
        "heatmap": normalized_heatmap,
        "category_image_auroc": category_auc,
        "image_anomaly_score": float(image_scores[selected_index]),
    }


def _plot_qualitative_examples(
    examples: list[dict], output_path: Path
) -> None:
    figure, axes = plt.subplots(
        len(examples),
        3,
        figsize=(12, 4.2 * len(examples)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, example in enumerate(examples):
        axes[row, 0].set_title(
            f"{example['category']} | Original test image\nCategory Image AUROC "
            f"{example['category_image_auroc']:.3f}\n"
            f"{example['scenario']} ({example['filename']}) | sample score "
            f"{example['image_anomaly_score']:.3f}",
            fontsize=9,
            pad=10,
        )
        axes[row, 1].set_title("Ground-truth anomaly mask", fontsize=10, pad=10)
        axes[row, 2].set_title("Predicted anomaly heatmap", fontsize=10, pad=10)
        axes[row, 0].imshow(example["image"])
        axes[row, 1].imshow(example["mask"], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(example["image"])
        axes[row, 2].imshow(
            example["heatmap"],
            cmap="jet",
            vmin=0,
            vmax=1,
            alpha=0.48,
        )
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])

    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap="jet"),
        ax=axes[:, 2].tolist(),
        fraction=0.035,
        pad=0.03,
    )
    colorbar.set_label("Normalized anomaly score")
    figure.suptitle(
        "MVTec AD 2 qualitative localization examples",
        fontsize=14,
        y=0.995,
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _markdown_results_table(results: pd.DataFrame) -> str:
    lines = [
        "| Dataset | Image AUROC | Pixel AUROC | AU-PRO |",
        "|---|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['Dataset']} | {row['Image_AUROC']:.4f} | "
            f"{row['Pixel_AUROC']:.4f} | {row['AU_PRO']:.4f} |"
        )
    return "\n".join(lines)


def _build_markdown_report(results: pd.DataFrame) -> str:
    indexed = results.set_index("Dataset")
    mvtec = indexed.loc["MVTec AD"]
    ad2 = indexed.loc["MVTec AD 2"]
    visa = indexed.loc["VisA"]
    ad2_image_drop = mvtec["Image_AUROC"] - ad2["Image_AUROC"]
    ad2_pixel_drop = mvtec["Pixel_AUROC"] - ad2["Pixel_AUROC"]
    ad2_pro_drop = mvtec["AU_PRO"] - ad2["AU_PRO"]
    visa_image_drop = mvtec["Image_AUROC"] - visa["Image_AUROC"]

    return f"""# Unsupervised Industrial Visual Anomaly Detection

## Abstract

Industrial visual anomaly detection is commonly evaluated on MVTec AD, a mature benchmark on which repeated optimization can obscure how well methods handle new acquisition conditions. This study evaluates a frozen configuration consisting of ImageNet-normalized baseline preprocessing, multi-layer DINOv2 features, a compact PatchCore-style nearest-neighbor memory bank, and Mahalanobis image-level scoring. Under a target-normal-reference protocol, the configuration reaches **{mvtec['Image_AUROC']:.3f} image AUROC** on full MVTec AD, but falls to **{ad2['Image_AUROC']:.3f}** on MVTec AD 2. On VisA it achieves **{visa['Image_AUROC']:.3f} image AUROC**. The strong dataset-to-dataset differences show that high performance on a saturated benchmark alone is not evidence of robust industrial deployment.

## Experimental Setup

The selected pipeline is fixed across all evaluations: baseline preprocessing resizes images to 256 × 256 and applies ImageNet normalization; DINOv2 intermediate representations are combined; PatchCore-style nearest-neighbor distances produce pixel anomaly maps; and a Mahalanobis distance over pooled image features produces image-level scores. The feature extractor is pretrained and frozen.

This is a **target-normal-reference adaptation** protocol. For each dataset and category, the frozen feature extractor is run again on that dataset's training split; those target-normal features build its PatchCore memory bank and fit its Mahalanobis reference distribution. Test labels and masks are used only for evaluation. Thus, the pipeline configuration and pretrained weights are frozen, but the normal reference is rebuilt for each dataset; these results are not zero-shot transfer results.

Evaluation uses all 15 MVTec AD categories (3,629 train and 1,725 test images), all 8 MVTec AD 2 categories (2,528 train and 1,084 public-test images), and all 12 VisA categories (7,694 train and 3,127 test images). The reported metrics are image AUROC, pixel AUROC, and AU-PRO (integrated to a false-positive-rate limit of 0.30).

## Results

{_markdown_results_table(results)}

## Discussion

The largest observed degradation is on MVTec AD 2: relative to full MVTec AD, image AUROC decreases by **{ad2_image_drop:.3f}**, pixel AUROC by **{ad2_pixel_drop:.3f}**, and AU-PRO by **{ad2_pro_drop:.3f}**. Image AUROC of {ad2['Image_AUROC']:.3f} is close to chance, while the pixel metrics indicate that localization also remains weak. This supports the claim that results on MVTec AD do not by themselves establish robustness to a newer evaluation domain.

Distribution shift is a plausible contributor. Changes in illumination can alter the appearance of otherwise normal surfaces, while transparent objects such as vials may provide weak or unstable visual cues. A nearest-neighbor model can then assign high distances to valid target-domain normal patterns or fail to separate subtle defects. These explanations are consistent with the dataset design and aggregate scores, but this experiment does not isolate lighting or transparency as causal factors; controlled per-condition and per-category analyses are needed.

VisA retains an image AUROC of **{visa['Image_AUROC']:.3f}**, only **{visa_image_drop:.3f}** below MVTec AD, and its pixel AUROC and AU-PRO are higher than the MVTec AD aggregate. One possible explanation is that the evaluated defect regions in VisA are more spatially separable by the selected representation and anomaly map. However, aggregate metrics cannot establish that explanation, and category composition, image acquisition, and mask characteristics may also affect the comparison.

The protocol uses target training normals for every dataset. Consequently, the results measure how well the frozen feature-and-scoring recipe adapts its normal reference to each target domain, not how a memory bank trained on MVTec AD transfers unchanged. The AD 2 degradation despite this target-normal reference is particularly concerning for deployment, while the VisA results show that cross-dataset behavior is not uniformly poor.

## Limitations

Localization remains a limitation: full MVTec AD AU-PRO is **{mvtec['AU_PRO']:.4f}**, and MVTec AD 2 AU-PRO is **{ad2['AU_PRO']:.4f}**. The PatchCore component is a CPU-oriented approximation rather than a canonical implementation: it uses a bounded per-category memory bank, grouped feature channels, and nearest-neighbor distances. It may discard useful patch information and does not include all coreset or reweighting procedures used by full PatchCore systems.

The experiments were run on CPU-only hardware, which constrained model and memory-bank scale and made broad hyperparameter sweeps expensive. The qualitative figure contains three deliberately selected examples and should not be interpreted as a representative performance estimate. Finally, category-level Image AUROC is reported in the qualitative figure; AUROC is not defined for a single image, so each image's anomaly score is also shown separately.

## Future Directions

Future work should evaluate test-time adaptation methods that preserve normal-only supervision, learn domain-invariant features, explore more sophisticated segmentation heads and memory-bank selection strategies, and report per-category and per-condition results. Evaluation on the Real-IAD Variety benchmark would provide another test of robustness across acquisition settings and object diversity. Ablations that separately control illumination, transparency, memory-bank size, and feature-layer choice would help determine which factors drive the observed changes.

## Conclusion

The selected foundation-model-based pipeline performs well on some dataset/metric combinations but does not generalize uniformly, with a pronounced drop on MVTec AD 2 even when target-domain normal references are available. These results show that foundation models require domain-specific adaptation and rigorous cross-dataset validation for robust industrial deployment.
"""


def generate(
    project_root: Path,
    *,
    results_csv: Path,
    cache_dir: Path,
) -> None:
    project_root = project_root.resolve()
    results_csv = (
        results_csv.resolve()
        if results_csv.is_absolute()
        else (project_root / results_csv).resolve()
    )
    cache_dir = (
        cache_dir.resolve()
        if cache_dir.is_absolute()
        else (project_root / cache_dir).resolve()
    )
    results = _read_results(results_csv)
    _plot_performance(results, project_root / BAR_CHART_FILE)
    print(f"Saved {project_root / BAR_CHART_FILE}")

    examples = []
    for category, (filename, scenario) in QUALITATIVE_SAMPLES.items():
        examples.append(_evaluate_qualitative_category(
            category,
            filename,
            scenario,
            project_root=project_root,
            cache_dir=cache_dir,
        ))
    _plot_qualitative_examples(examples, project_root / QUALITATIVE_FILE)
    print(f"Saved {project_root / QUALITATIVE_FILE}")

    report_path = project_root / REPORT_FILE
    report_path.write_text(_build_markdown_report(results), encoding="utf-8")
    print(f"Saved {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate paper-ready plots, qualitative results, and report."
    )
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--results-csv", type=Path, default=Path(RESULTS_CSV))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    args = parser.parse_args()
    generate(
        args.project_root,
        results_csv=args.results_csv,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
