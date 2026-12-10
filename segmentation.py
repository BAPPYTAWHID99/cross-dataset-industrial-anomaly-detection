from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors


def _validate_features(
    train_features: torch.Tensor, test_features: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if train_features.ndim != 4 or test_features.ndim != 4:
        raise ValueError("Features must have shape [N, C, H, W].")
    if train_features.shape[1:] != test_features.shape[1:]:
        raise ValueError("Train and test feature maps must have matching C, H, W.")
    if train_features.shape[0] == 0 or test_features.shape[0] == 0:
        raise ValueError("Train and test feature batches must not be empty.")
    return train_features.detach().cpu(), test_features.detach().cpu()


def _mean_reference(features: torch.Tensor, chunk_size: int = 16) -> torch.Tensor:
    reference = torch.zeros(features.shape[1:], dtype=torch.float32)
    for start in range(0, features.shape[0], chunk_size):
        reference.add_(features[start:start + chunk_size].float().sum(dim=0))
    return reference.div_(features.shape[0])


def _deviation_map(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    chunk_size: int = 8,
) -> torch.Tensor:
    reference = _mean_reference(train_features)
    maps = []
    for start in range(0, test_features.shape[0], chunk_size):
        difference = test_features[start:start + chunk_size].float() - reference
        maps.append(difference.square().mean(dim=1).sqrt())
    return torch.cat(maps, dim=0)


def _upsample_map(score_map: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    if score_map.shape[-2:] == shape:
        return score_map
    return F.interpolate(
        score_map.unsqueeze(1), size=shape, mode="bilinear", align_corners=False
    ).squeeze(1)


def _grouped_channels(features: torch.Tensor, target_channels: int = 32) -> torch.Tensor:
    channels = features.shape[1]
    target_channels = min(channels, target_channels)
    if channels % target_channels:
        raise ValueError(
            f"Feature channels ({channels}) must be divisible by "
            f"the compact dimension ({target_channels})."
        )
    batch, _, height, width = features.shape
    return features.reshape(
        batch, target_channels, channels // target_channels, height, width
    ).mean(dim=2)


def compact_patch_vectors(
    features: torch.Tensor, compact_channels: int = 32
) -> np.ndarray:
    """Convert one feature batch to CPU-sized [patches, channels] vectors."""
    if features.ndim != 4 or features.shape[0] == 0:
        raise ValueError("features must have non-empty [N,C,H,W] shape.")
    compact = _grouped_channels(features.detach().cpu(), compact_channels)
    return (
        compact.permute(0, 2, 3, 1)
        .reshape(-1, compact_channels)
        .float()
        .numpy()
    )


def seg_patchcore_with_memory_bank(
    memory_bank: np.ndarray | torch.Tensor,
    test_features: torch.Tensor,
    *,
    query_batch_size: int = 4096,
) -> torch.Tensor:
    """Score test patches against a prebuilt compact PatchCore memory bank."""
    if test_features.ndim != 4 or test_features.shape[0] == 0:
        raise ValueError("test_features must have non-empty [N,C,H,W] shape.")
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be positive.")
    bank = (
        memory_bank.detach().cpu().numpy()
        if isinstance(memory_bank, torch.Tensor)
        else np.asarray(memory_bank)
    )
    if bank.ndim != 2 or bank.shape[0] == 0 or not np.isfinite(bank).all():
        raise ValueError("memory_bank must be a non-empty finite [M,D] matrix.")
    compact_test = compact_patch_vectors(
        test_features, compact_channels=bank.shape[1]
    )

    neighbors = NearestNeighbors(n_neighbors=1, n_jobs=-1, algorithm="auto")
    neighbors.fit(bank.astype(np.float32, copy=False))
    distances = np.empty(compact_test.shape[0], dtype=np.float32)
    for start in range(0, compact_test.shape[0], query_batch_size):
        end = min(start + query_batch_size, compact_test.shape[0])
        distances[start:end] = neighbors.kneighbors(
            compact_test[start:end], return_distance=True
        )[0][:, 0]
    return torch.from_numpy(distances.reshape(
        test_features.shape[0], test_features.shape[2], test_features.shape[3]
    ))


def seg_reconstruction(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
) -> torch.Tensor:
    """Continuous per-patch error from the normal training feature mean."""
    train_features, test_features = _validate_features(train_features, test_features)
    return _deviation_map(train_features, test_features)


def seg_patchcore(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    *,
    max_bank_size: int = 1024,
    compact_channels: int = 32,
    query_batch_size: int = 4096,
) -> torch.Tensor:
    """CPU-sized PatchCore approximation using a subsampled KNN memory bank."""
    train_features, test_features = _validate_features(train_features, test_features)
    if max_bank_size <= 0 or query_batch_size <= 0:
        raise ValueError("Memory-bank and query batch sizes must be positive.")

    train_bank = compact_patch_vectors(train_features, compact_channels)
    if train_bank.shape[0] > max_bank_size:
        selected = np.linspace(
            0, train_bank.shape[0] - 1, num=max_bank_size, dtype=np.int64
        )
        train_bank = train_bank[selected]
    return seg_patchcore_with_memory_bank(
        train_bank,
        test_features,
        query_batch_size=query_batch_size,
    )


def seg_student_teacher(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    *,
    teacher_train_features: torch.Tensor | None = None,
    teacher_test_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Continuous discrepancy map; can compare a separate teacher backbone."""
    train_features, test_features = _validate_features(train_features, test_features)
    if (teacher_train_features is None) != (teacher_test_features is None):
        raise ValueError("Provide both teacher train and test features, or neither.")

    if teacher_train_features is not None and teacher_test_features is not None:
        teacher_train_features, teacher_test_features = _validate_features(
            teacher_train_features, teacher_test_features
        )
        if (
            teacher_train_features.shape[0] != train_features.shape[0]
            or teacher_test_features.shape[0] != test_features.shape[0]
        ):
            raise ValueError("Student and teacher batches must contain the same images.")
        student_map = _deviation_map(train_features, test_features)
        teacher_map = _deviation_map(teacher_train_features, teacher_test_features)
        teacher_map = _upsample_map(teacher_map, student_map.shape[-2:])
        student_scale = student_map.median().clamp_min(1e-6)
        teacher_scale = teacher_map.median().clamp_min(1e-6)
        return (student_map / student_scale - teacher_map / teacher_scale).abs()

    if train_features.shape[1] == 1152:
        train_layers = train_features.chunk(3, dim=1)
        test_layers = test_features.chunk(3, dim=1)
        student_map = _deviation_map(train_layers[0], test_layers[0])
        teacher_map = _deviation_map(train_layers[-1], test_layers[-1])
        student_scale = student_map.median().clamp_min(1e-6)
        teacher_scale = teacher_map.median().clamp_min(1e-6)
        return (student_map / student_scale - teacher_map / teacher_scale).abs()

    if train_features.shape[1] >= 2 and train_features.shape[1] % 2 == 0:
        train_student, train_teacher = train_features.chunk(2, dim=1)
        test_student, test_teacher = test_features.chunk(2, dim=1)
        student_map = _deviation_map(train_student, test_student)
        teacher_map = _deviation_map(train_teacher, test_teacher)
        student_scale = student_map.median().clamp_min(1e-6)
        teacher_scale = teacher_map.median().clamp_min(1e-6)
        return (student_map / student_scale - teacher_map / teacher_scale).abs()
    return _deviation_map(train_features, test_features)


def seg_multiscale_fusion(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
) -> torch.Tensor:
    """Fuse layerwise DINOv2 deviations, or spatial-scale deviations otherwise."""
    train_features, test_features = _validate_features(train_features, test_features)
    channels = train_features.shape[1]

    if channels == 1152:
        layer_maps = []
        for train_layer, test_layer in zip(
            train_features.chunk(3, dim=1), test_features.chunk(3, dim=1)
        ):
            layer_maps.append(_deviation_map(train_layer, test_layer))
        return torch.stack(layer_maps, dim=0).mean(dim=0)

    height, width = train_features.shape[-2:]
    maps = []
    for divisor in (1, 2, 4):
        target_size = (max(1, height // divisor), max(1, width // divisor))
        if target_size == (height, width):
            train_scale, test_scale = train_features, test_features
        else:
            train_scale = F.adaptive_avg_pool2d(train_features, target_size)
            test_scale = F.adaptive_avg_pool2d(test_features, target_size)
        maps.append(_upsample_map(
            _deviation_map(train_scale, test_scale), (height, width)
        ))
    return torch.stack(maps, dim=0).mean(dim=0)
