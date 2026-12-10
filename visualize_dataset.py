from pathlib import Path
import argparse
import random

import matplotlib.pyplot as plt
import torch

from dataloaders import make_dataset


def tensor_to_image(tensor: torch.Tensor) -> object:
    image = tensor.detach().cpu()
    if image.ndim == 3:
        image = image.permute(1, 2, 0)
    return image.clamp(0, 1).numpy()


def sample_and_plot(dataset_name: str, project_root: Path, seed: int = 42) -> None:
    random.seed(seed)
    dataset = make_dataset(dataset_name, project_root, split="test")
    normals = [i for i, sample in enumerate(dataset) if sample["label"].item() == 0]
    anomalies = [i for i, sample in enumerate(dataset) if sample["label"].item() == 1]
    selected = random.sample(normals, k=min(5, len(normals))) + random.sample(
        anomalies, k=min(5, len(anomalies))
    )

    if not selected:
        print(f"No test samples found for {dataset_name}.")
        return

    columns = 5
    rows = 2
    fig, axes = plt.subplots(rows, columns, figsize=(15, 6))
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")

    for position, index in enumerate(selected):
        sample = dataset[index]
        ax = axes[position]
        ax.imshow(tensor_to_image(sample["image"]))
        mask = sample["mask"].numpy()
        ax.imshow(mask, cmap="Reds", alpha=0.45 if mask.any() else 0.0)
        ax.set_title(
            f"{dataset_name}\n{sample['category']} | "
            f"{'normal' if sample['label'].item() == 0 else 'anomaly'}"
        )
        ax.axis("off")

    fig.tight_layout()
    output = project_root / f"{dataset_name}_sample_grid.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for name in ("mvtec_ad", "mvtec_ad_2", "visa_extended"):
        sample_and_plot(name, args.root, args.seed)


if __name__ == "__main__":
    main()
