from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from utils import SUBSET_CATEGORIES, SubsetDataset


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
DEFAULT_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    mask_paths: tuple[Path, ...]
    label: int
    category: str


def _image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _category_dirs(root: Path, category: str | None) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if category is not None:
        category_path = root / category
        if not category_path.is_dir():
            raise FileNotFoundError(f"Dataset category does not exist: {category_path}")
        return [category_path]
    return sorted(path for path in root.iterdir() if path.is_dir())


class IndustrialAnomalyDataset(Dataset):
    def __init__(
        self,
        samples: list[SampleRecord],
        transform: Callable | None = None,
        image_size: int = 256,
    ) -> None:
        self.samples = samples
        self.transform = transform or DEFAULT_TRANSFORM
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Could not read image: {sample.image_path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for mask_path in sample.mask_paths:
            mask_image = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_image is None:
                raise OSError(f"Could not read ground-truth mask: {mask_path}")
            if mask_image.shape != mask.shape:
                mask_image = cv2.resize(
                    mask_image,
                    (mask.shape[1], mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = np.maximum(mask, mask_image)

        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        return {
            "image": self.transform(image),
            "mask": torch.from_numpy((mask > 0).astype(np.uint8)),
            "label": torch.tensor(sample.label, dtype=torch.long),
            "category": sample.category,
            "image_path": str(sample.image_path),
        }


class MVTecADDataset(IndustrialAnomalyDataset):
    """MVTec AD using category/train|test/<defect> folder structure."""

    def __init__(
        self,
        root: str | Path,
        split: str = "test",
        category: str | None = None,
        transform: Callable | None = None,
        image_size: int = 256,
    ) -> None:
        root = Path(root)
        samples: list[SampleRecord] = []
        for category_dir in _category_dirs(root, category):
            split_dir = category_dir / split
            if not split_dir.is_dir():
                continue
            for defect_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
                label = int(defect_dir.name.lower() != "good")
                for image_path in _image_files(defect_dir):
                    mask_path = (
                        category_dir / "ground_truth" / defect_dir.name /
                        f"{image_path.stem}_mask.png"
                    )
                    masks = (mask_path,) if label and mask_path.is_file() else ()
                    samples.append(
                        SampleRecord(image_path, masks, label, category_dir.name)
                    )
        super().__init__(samples, transform=transform, image_size=image_size)


class MVTecAD2Dataset(IndustrialAnomalyDataset):
    """MVTec AD 2; defaults to the labeled test_public split."""

    def __init__(
        self,
        root: str | Path,
        split: str = "test_public",
        category: str | None = None,
        transform: Callable | None = None,
        image_size: int = 256,
    ) -> None:
        root = Path(root)
        samples: list[SampleRecord] = []
        for category_dir in _category_dirs(root, category):
            split_dir = category_dir / split
            if not split_dir.is_dir():
                continue
            for label_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
                if label_dir.name == "ground_truth":
                    continue
                label = int(label_dir.name.lower() not in {"good", "normal"})
                for image_path in _image_files(label_dir):
                    mask_candidates = (
                        split_dir / "ground_truth" / label_dir.name /
                        f"{image_path.stem}_mask.png",
                        category_dir / "ground_truth" / label_dir.name /
                        f"{image_path.stem}_mask.png",
                    )
                    masks = (
                        (next(path for path in mask_candidates if path.is_file()),)
                        if label and any(path.is_file() for path in mask_candidates)
                        else ()
                    )
                    samples.append(
                        SampleRecord(image_path, masks, label, category_dir.name)
                    )
        super().__init__(samples, transform=transform, image_size=image_size)


class VisADataset(IndustrialAnomalyDataset):
    """VisA one-class protocol: normal-only train split, labeled test split."""

    def __init__(
        self,
        root: str | Path,
        split: str = "test",
        category: str | None = None,
        transform: Callable | None = None,
        image_size: int = 256,
    ) -> None:
        root = Path(root)
        metadata_path = root / "meta.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"VisA metadata file not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if split not in metadata:
            raise ValueError(
                f"Unknown VisA split '{split}'; available splits: "
                f"{', '.join(metadata.keys())}"
            )

        samples: list[SampleRecord] = []
        split_metadata = metadata[split]
        categories = (
            {category: split_metadata.get(category, [])}
            if category else split_metadata
        )
        for category_name, entries in categories.items():
            for entry in entries:
                image_path = root / entry["image_path"]
                label = int(entry.get("Anomaly", 0))
                if split == "train" and label != 0:
                    continue

                defects = entry.get("defects") or {}
                if isinstance(defects, dict):
                    mask_paths = tuple(
                        root / relative_path
                        for relative_path in defects.values()
                        if isinstance(relative_path, str)
                        and (root / relative_path).is_file()
                    )
                else:
                    mask_paths = ()
                samples.append(
                    SampleRecord(image_path, mask_paths, label, category_name)
                )
        super().__init__(samples, transform=transform, image_size=image_size)


def load_dataset(
    dataset_name: str,
    *,
    project_root: str | Path | None = None,
    split: str | None = None,
    category: str | None = None,
    subset: bool = False,
    transform: Callable | None = None,
    image_size: int = 256,
) -> Dataset:
    """Create one of the supported datasets; subset=True limits MVTec AD categories."""
    project_root = Path(project_root or Path(__file__).resolve().parent)
    dataset_roots = {
        "mvtec_ad": project_root / "dataset" / "mvtec_anomaly_detection",
        "mvtec_ad_2": project_root / "dataset" / "mvtec_ad_2",
        "visa_extended": project_root / "dataset" / "visa_extended" / "visa_extended",
    }
    if dataset_name not in dataset_roots:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Choose from {', '.join(dataset_roots)}."
        )

    defaults = {
        "mvtec_ad": "test",
        "mvtec_ad_2": "test_public",
        "visa_extended": "test",
    }
    dataset_types = {
        "mvtec_ad": MVTecADDataset,
        "mvtec_ad_2": MVTecAD2Dataset,
        "visa_extended": VisADataset,
    }
    dataset = dataset_types[dataset_name](
        dataset_roots[dataset_name],
        split=split or defaults[dataset_name],
        category=category,
        transform=transform,
        image_size=image_size,
    )
    if subset and dataset_name == "mvtec_ad":
        dataset = SubsetDataset(dataset, SUBSET_CATEGORIES)
    return dataset
