from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent

REQUIRED_DATASETS = {
    "mvtec_ad": PROJECT_ROOT / "dataset" / "mvtec_anomaly_detection",
    "mvtec_ad_2": PROJECT_ROOT / "dataset" / "mvtec_ad_2",
    "visa_extended": PROJECT_ROOT / "dataset" / "visa_extended" / "visa_extended",
}


def main() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    for name, path in REQUIRED_DATASETS.items():
        print(f"{name}: {path} ({'accessible' if path.is_dir() else 'MISSING'})")

    visa_meta = REQUIRED_DATASETS["visa_extended"] / "meta.json"
    print(f"VisA meta.json: {'accessible' if visa_meta.is_file() else 'MISSING'}")


if __name__ == "__main__":
    main()
