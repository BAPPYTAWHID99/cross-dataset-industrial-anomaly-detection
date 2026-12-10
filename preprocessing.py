from __future__ import annotations

import cv2
import numpy as np
import pywt
import torch
from PIL import Image
from torchvision.transforms import functional as TF


IMAGE_SIZE = (256, 256)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError("image must be a PIL Image or a NumPy array.")

    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("Expected an RGB/RGBA image or a 2D grayscale image.")
    array = array[:, :, :3]
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            raise ValueError("Image contains non-finite pixel values.")
        if array.size and array.min() >= 0 and array.max() <= 1:
            array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def _to_normalized_tensor(image: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


def _apply_clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def _apply_dwt(image: np.ndarray, detail_gain: float = 1.5) -> np.ndarray:
    enhanced_channels = []
    for channel in cv2.split(image.astype(np.float32)):
        approximation, (horizontal, vertical, diagonal) = pywt.dwt2(
            channel, wavelet="haar", mode="symmetric"
        )
        enhanced = pywt.idwt2(
            (
                approximation,
                (
                    horizontal * detail_gain,
                    vertical * detail_gain,
                    diagonal * detail_gain,
                ),
            ),
            wavelet="haar",
            mode="symmetric",
        )
        enhanced_channels.append(enhanced[: image.shape[0], : image.shape[1]])
    result = np.stack(enhanced_channels, axis=2)
    return np.clip(result, 0, 255).astype(np.uint8)


def preprocess_baseline(image: Image.Image | np.ndarray) -> torch.Tensor:
    """Resize to 256x256, convert to CHW float, and apply ImageNet normalization."""
    return _to_normalized_tensor(_to_rgb_uint8(image))


def preprocess_clahe(image: Image.Image | np.ndarray) -> torch.Tensor:
    """Apply CLAHE to the LAB lightness channel before ImageNet normalization."""
    rgb = _to_rgb_uint8(image)
    return _to_normalized_tensor(_apply_clahe(rgb))


def preprocess_dwt(image: Image.Image | np.ndarray) -> torch.Tensor:
    """Enhance wavelet detail coefficients before ImageNet normalization."""
    rgb = _to_rgb_uint8(image)
    return _to_normalized_tensor(_apply_dwt(rgb))


def preprocess_hybrid(image: Image.Image | np.ndarray) -> torch.Tensor:
    """Apply CLAHE followed by DWT detail enhancement."""
    rgb = _to_rgb_uint8(image)
    enhanced = _apply_dwt(_apply_clahe(rgb))
    return _to_normalized_tensor(enhanced)
