from __future__ import annotations

from functools import lru_cache

import timm
import torch
from torch import nn

from utils import CPU_THREADS


DINOV2_MODEL_NAME = "vit_small_patch14_dinov2"
VIT_MODEL_NAME = "vit_base_patch16_224.augreg_in1k"
INPUT_SIZE = 256
DINOV2_LAYER_INDICES = (3, 7, 11)


def _prepare_batch(images: torch.Tensor) -> torch.Tensor:
    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a PyTorch tensor.")
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected images with shape [3,H,W] or [N,3,H,W].")
    if not images.is_floating_point():
        images = images.float()
    return images.to(device="cpu", dtype=torch.float32).contiguous()


@lru_cache(maxsize=4)
def _load_model(model_name: str, pretrained: bool) -> nn.Module:
    model_kwargs = {
        "pretrained": pretrained,
        "num_classes": 0,
    }
    if model_name == "resnet50":
        model = timm.create_model(
            model_name, **model_kwargs, global_pool=""
        )
    else:
        model = timm.create_model(
            model_name,
            **model_kwargs,
            img_size=INPUT_SIZE,
            global_pool="",
        )
    model.cpu().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.set_num_threads(CPU_THREADS)
    return model


def _last_layer_map(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    blocks = getattr(model, "blocks", None)
    forward_intermediates = getattr(model, "forward_intermediates", None)
    if blocks is None or not callable(forward_intermediates):
        raise TypeError("The selected model does not expose ViT intermediate layers.")
    maps = forward_intermediates(
        images,
        indices=[len(blocks) - 1],
        norm=True,
        output_fmt="NCHW",
        intermediates_only=True,
    )
    return maps[0].contiguous()


def extract_resnet(
    images: torch.Tensor, *, pretrained: bool = True
) -> torch.Tensor:
    """Extract ResNet-50 final convolutional feature maps on CPU."""
    batch = _prepare_batch(images)
    model = _load_model("resnet50", pretrained)
    with torch.inference_mode():
        return model.forward_features(batch).contiguous()


def extract_vit(
    images: torch.Tensor, *, pretrained: bool = True
) -> torch.Tensor:
    """Extract standard ViT-B/16 final-block features as [N,C,H,W]."""
    batch = _prepare_batch(images)
    model = _load_model(VIT_MODEL_NAME, pretrained)
    with torch.inference_mode():
        return _last_layer_map(model, batch)


def extract_dinov2(
    images: torch.Tensor, *, pretrained: bool = True
) -> torch.Tensor:
    """Extract frozen DINOv2 final-block features as [N,C,H,W]."""
    batch = _prepare_batch(images)
    model = _load_model(DINOV2_MODEL_NAME, pretrained)
    with torch.inference_mode():
        return _last_layer_map(model, batch)


def extract_dinov2_multilayer(
    images: torch.Tensor, *, pretrained: bool = True
) -> torch.Tensor:
    """Concatenate normalized DINOv2 block 3, 7, and 11 feature maps by channel."""
    batch = _prepare_batch(images)
    model = _load_model(DINOV2_MODEL_NAME, pretrained)
    blocks = getattr(model, "blocks", None)
    forward_intermediates = getattr(model, "forward_intermediates", None)
    if (
        blocks is None
        or len(blocks) <= max(DINOV2_LAYER_INDICES)
        or not callable(forward_intermediates)
    ):
        raise TypeError("The DINOv2 backbone does not contain the requested blocks.")
    with torch.inference_mode():
        feature_maps = forward_intermediates(
            batch,
            indices=list(DINOV2_LAYER_INDICES),
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
    return torch.cat(feature_maps, dim=1).contiguous()
