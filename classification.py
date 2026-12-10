from __future__ import annotations

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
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


def _image_embeddings(
    features: torch.Tensor, compact_channels: int = 64, chunk_size: int = 32
) -> np.ndarray:
    pooled_array = np.empty(
        (features.shape[0], features.shape[1]), dtype=np.float32
    )
    for start in range(0, features.shape[0], chunk_size):
        end = min(start + chunk_size, features.shape[0])
        pooled_array[start:end] = (
            features[start:end]
            .float()
            .mean(dim=(2, 3))
            .numpy()
        )
    pooled = torch.from_numpy(pooled_array)
    channels = pooled.shape[1]
    compact_channels = min(channels, compact_channels)
    if channels % compact_channels:
        pooled = torch.nn.functional.adaptive_avg_pool1d(
            pooled.unsqueeze(1), compact_channels
        ).squeeze(1)
    else:
        pooled = pooled.reshape(
            pooled.shape[0], compact_channels, channels // compact_channels
        ).mean(dim=2)
    return pooled.numpy().astype(np.float32, copy=False)


def image_level_embeddings(
    features: torch.Tensor, *, compact_channels: int = 64
) -> np.ndarray:
    """Create compact CPU image descriptors from feature-map batches."""
    if features.ndim != 4 or features.shape[0] == 0:
        raise ValueError("features must have non-empty [N,C,H,W] shape.")
    if compact_channels <= 0:
        raise ValueError("compact_channels must be positive.")
    return _image_embeddings(features.detach().cpu(), compact_channels)


def classify_mahalanobis_from_embeddings(
    train_vectors: np.ndarray, test_vectors: np.ndarray
) -> np.ndarray:
    """Score compact image descriptors using a shrinkage Gaussian reference."""
    train_vectors = np.asarray(train_vectors, dtype=np.float32)
    test_vectors = np.asarray(test_vectors, dtype=np.float32)
    if (
        train_vectors.ndim != 2
        or test_vectors.ndim != 2
        or train_vectors.shape[1] != test_vectors.shape[1]
    ):
        raise ValueError("Train and test embeddings must be compatible 2D matrices.")
    if train_vectors.shape[0] < 2 or test_vectors.shape[0] == 0:
        raise ValueError("Mahalanobis scoring requires at least two normal samples.")
    if not np.isfinite(train_vectors).all() or not np.isfinite(test_vectors).all():
        raise ValueError("Embeddings must contain only finite values.")

    gaussian = LedoitWolf().fit(train_vectors)
    covariance_inverse = np.linalg.pinv(gaussian.covariance_)
    differences = test_vectors - gaussian.location_
    squared_distances = np.einsum(
        "ni,ij,nj->n", differences, covariance_inverse, differences,
        optimize=True,
    )
    return np.sqrt(np.maximum(squared_distances, 0.0))


def _score_vector(scores: torch.Tensor | np.ndarray) -> np.ndarray:
    values = (
        scores.detach().cpu().numpy()
        if isinstance(scores, torch.Tensor)
        else np.asarray(scores)
    )
    values = values.reshape(-1).astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be finite.")
    return values


def classify_mahalanobis(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
) -> np.ndarray:
    """Fit a shrinkage Gaussian on pooled normal features and score by distance."""
    train_features, test_features = _validate_features(train_features, test_features)
    return classify_mahalanobis_from_embeddings(
        image_level_embeddings(train_features),
        image_level_embeddings(test_features),
    )


def classify_knn(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    *,
    n_neighbors: int = 1,
) -> np.ndarray:
    """Score each test image by its nearest normal global feature embedding."""
    train_features, test_features = _validate_features(train_features, test_features)
    if n_neighbors <= 0:
        raise ValueError("n_neighbors must be positive.")
    train_vectors = _image_embeddings(train_features)
    test_vectors = _image_embeddings(test_features)
    neighbors = NearestNeighbors(
        n_neighbors=min(n_neighbors, len(train_vectors)),
        n_jobs=-1,
        algorithm="auto",
    )
    neighbors.fit(train_vectors)
    return neighbors.kneighbors(test_vectors, return_distance=True)[0].mean(axis=1)


def classify_student_teacher_score(
    anomaly_maps: torch.Tensor | np.ndarray,
    *,
    top_fraction: float = 0.10,
) -> np.ndarray:
    """Aggregate each anomaly map by the mean of its highest-scoring pixels."""
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in the interval (0, 1].")
    maps = (
        anomaly_maps.detach().cpu().numpy()
        if isinstance(anomaly_maps, torch.Tensor)
        else np.asarray(anomaly_maps)
    )
    if maps.ndim == 2:
        maps = maps[None, ...]
    if maps.ndim != 3 or not np.isfinite(maps).all():
        raise ValueError("anomaly_maps must be finite [N,H,W] maps.")
    flattened = maps.reshape(maps.shape[0], -1)
    count = max(1, int(np.ceil(flattened.shape[1] * top_fraction)))
    top = np.partition(flattened, flattened.shape[1] - count, axis=1)[:, -count:]
    return top.mean(axis=1)


def classify_ensemble(
    reconstruction_scores: torch.Tensor | np.ndarray,
    knn_scores: torch.Tensor | np.ndarray,
    *,
    weights: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Min-max normalize reconstruction/KNN scores and combine them by weight."""
    reconstruction = _score_vector(reconstruction_scores)
    knn = _score_vector(knn_scores)
    if reconstruction.shape != knn.shape:
        raise ValueError("Reconstruction and KNN score arrays must have equal length.")
    if (
        len(weights) != 2
        or any(not np.isfinite(weight) or weight < 0 for weight in weights)
    ):
        raise ValueError("weights must contain two non-negative values.")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("At least one ensemble weight must be positive.")

    def normalize(values: np.ndarray) -> np.ndarray:
        span = float(values.max() - values.min())
        return (values - values.min()) / span if span > 0 else np.zeros_like(values)

    return (
        weights[0] * normalize(reconstruction)
        + weights[1] * normalize(knn)
    ) / weight_sum
