"""Compatibility imports for scripts created before dataset_loader.py."""

from dataset_loader import (  # noqa: F401
    MVTecAD2Dataset,
    MVTecADDataset,
    VisADataset,
    load_dataset,
)


def make_dataset(
    dataset_name: str,
    project_root,
    split: str = "test",
    category: str | None = None,
    transform=None,
):
    return load_dataset(
        dataset_name,
        project_root=project_root,
        split=split,
        category=category,
        transform=transform,
    )


def resolve_dataset_root(dataset: str, project_root=None):
    from pathlib import Path

    root = Path(project_root or Path.cwd()).resolve()
    relative = {
        "mvtec_ad": Path("dataset/mvtec_anomaly_detection"),
        "mvtec_ad_2": Path("dataset/mvtec_ad_2"),
        "visa_extended": Path("dataset/visa_extended/visa_extended"),
    }
    if dataset not in relative:
        raise ValueError(f"Unknown dataset '{dataset}'.")
    return root / relative[dataset]
