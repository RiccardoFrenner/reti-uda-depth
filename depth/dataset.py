"""Aligned RGB/depth datasets for low-light depth adaptation."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn import functional as F

from .manifest import DepthPair, read_manifest


def _rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class AlignedDepthDataset(Dataset):
    """Apply identical crops/flips to low-light RGB and cached teacher depth."""

    def __init__(self, image_root: Path, manifest: Path, crop_size: int = 384, split: str = "train", validation_images: int = 128, seed: int = 42) -> None:
        if split not in {"train", "validation", "all"}:
            raise ValueError(split)
        self.image_root = image_root
        pairs = read_manifest(manifest)
        validation = sorted(pairs, key=lambda pair: hashlib.sha256(f"{seed}:{pair.sample_id}".encode()).digest())[:validation_images]
        validation_ids = {pair.sample_id for pair in validation}
        self.pairs = pairs if split == "all" else [pair for pair in pairs if (pair.sample_id in validation_ids) == (split == "validation")]
        self.crop_size = crop_size
        self.split = split

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        pair = self.pairs[index]
        low_light = _rgb(self.image_root / pair.low_light)
        with np.load(pair.depth) as archive:
            target = torch.from_numpy(archive["depth"].astype(np.float32, copy=False))[None]
        if target.shape[-2:] != low_light.shape[-2:]:
            if pair.regime != "official_synthetic":
                raise ValueError(f"Unaligned cache for {pair.sample_id}: RGB {tuple(low_light.shape)} depth {tuple(target.shape)}")
            # Official StyleID generation warps every source to 408x648. Apply
            # that exact coordinate transform to scalar depth before any shared
            # crop/flip; never resize a colorized visualization.
            target = F.interpolate(target[None], low_light.shape[-2:], mode="bilinear", align_corners=False)[0]
        height, width = low_light.shape[-2:]
        crop = min(self.crop_size, height, width)
        if self.split == "train":
            top = random.randint(0, height - crop)
            left = random.randint(0, width - crop)
            flip = random.random() < 0.5
        else:
            top, left, flip = (height - crop) // 2, (width - crop) // 2, False
        low_light = low_light[:, top : top + crop, left : left + crop]
        target = target[:, top : top + crop, left : left + crop]
        if flip:
            low_light = low_light.flip(-1)
            target = target.flip(-1)
        return {"low_light": low_light, "target_depth": target, "sample_id": pair.sample_id}


class AlignedEnhancementDataset(Dataset):
    """Return synthetic low-light and its geometrically aligned well-lit source.

    StyleID synthetic images use a fixed 408x648 canvas. The source image is
    resized to that exact canvas before the same crop and flip are applied to
    both tensors. This mirrors the coordinate treatment used for pseudo-depth.
    """

    def __init__(
        self,
        synthetic_root: Path,
        source_root: Path,
        manifest: Path,
        crop_size: int = 384,
        split: str = "train",
        validation_images: int = 128,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "validation", "all"}:
            raise ValueError(split)
        pairs = read_manifest(manifest)
        validation = sorted(pairs, key=lambda pair: hashlib.sha256(f"{seed}:{pair.sample_id}".encode()).digest())[:validation_images]
        validation_ids = {pair.sample_id for pair in validation}
        self.pairs = pairs if split == "all" else [pair for pair in pairs if (pair.sample_id in validation_ids) == (split == "validation")]
        self.synthetic_root = synthetic_root
        self.source_root = source_root
        self.crop_size = crop_size
        self.split = split

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        pair = self.pairs[index]
        low_light = _rgb(self.synthetic_root / pair.low_light)
        well_lit = _rgb(self.source_root / pair.well_lit)
        if well_lit.shape[-2:] != low_light.shape[-2:]:
            well_lit = F.interpolate(well_lit[None], low_light.shape[-2:], mode="bicubic", align_corners=False, antialias=True)[0]
        height, width = low_light.shape[-2:]
        crop = min(self.crop_size, height, width)
        if self.split == "train":
            top = random.randint(0, height - crop)
            left = random.randint(0, width - crop)
            flip = random.random() < 0.5
        else:
            top, left, flip = (height - crop) // 2, (width - crop) // 2, False
        low_light = low_light[:, top : top + crop, left : left + crop]
        well_lit = well_lit[:, top : top + crop, left : left + crop]
        if flip:
            low_light = low_light.flip(-1)
            well_lit = well_lit.flip(-1)
        return {"low_light": low_light, "well_lit": well_lit, "sample_id": pair.sample_id}
