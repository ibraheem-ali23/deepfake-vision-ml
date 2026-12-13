"""Image / sequence transforms built on ``torchvision.transforms.v2``.

Temporal consistency: a face sequence is passed as ONE tensor of shape
``(T, C, H, W)``. v2 transforms treat leading dimensions as a batch and draw
their random parameters once per call, so every frame of a clip gets the same
crop, flip and colour jitter. Per-frame random augmentation would inject
artificial flicker - exactly the kind of temporal artefact the Bi-LSTM/Bi-GRU
models are supposed to detect in fakes.

Augmentations are deliberately mild: heavy blur/compression would erase the
subtle blending artefacts that separate real from fake faces.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torchvision.transforms import v2


def build_transforms(cfg: Mapping, train: bool) -> v2.Compose:
    pp = cfg["preprocessing"]
    size = int(pp["image_size"])
    mean, std = pp["normalize_mean"], pp["normalize_std"]

    if not train:
        return v2.Compose(
            [
                v2.Resize((size, size), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean, std),
            ]
        )

    aug = pp.get("augment", {})
    ops: list = [
        v2.RandomResizedCrop((size, size), scale=tuple(aug.get("random_resized_crop_scale", (0.85, 1.0))), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(p=float(aug.get("hflip_p", 0.5))),
    ]
    cj = aug.get("color_jitter")
    if cj:
        ops.append(v2.ColorJitter(*cj))
    if aug.get("gaussian_blur_p", 0) > 0:
        ops.append(v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=float(aug["gaussian_blur_p"])))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    if aug.get("random_erasing_p", 0) > 0:
        ops.append(v2.RandomErasing(p=float(aug["random_erasing_p"]), scale=(0.02, 0.1)))
    return v2.Compose(ops)


def denormalize(x: torch.Tensor, cfg: Mapping) -> torch.Tensor:
    """Undo ImageNet normalisation -> values in [0, 1] (for plots / Grad-CAM overlays)."""
    pp = cfg["preprocessing"]
    mean = torch.tensor(pp["normalize_mean"], dtype=x.dtype, device=x.device).view(-1, 1, 1)
    std = torch.tensor(pp["normalize_std"], dtype=x.dtype, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)
