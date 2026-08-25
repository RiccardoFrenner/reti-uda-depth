"""Leakage-auditable MiDaS loading with hierarchical feature exposure."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LOGGER = logging.getLogger(__name__)

MODEL_TYPES = {
    "dpt_beit_large_512": "DPT_BEiT_L_512",
    "dpt_swin2_base_384": "DPT_SwinV2_B_384",
    "dpt_swin2_tiny_256": "DPT_SwinV2_T_256",
}
MODEL_RESOLUTION = {"dpt_beit_large_512": 512, "dpt_swin2_base_384": 384, "dpt_swin2_tiny_256": 256}


class MidasDepthModel(nn.Module):
    """MiDaS wrapper returning raw relative inverse depth and encoder features."""

    def __init__(self, model: nn.Module, model_name: str) -> None:
        super().__init__()
        self.model = model
        self.model_name = model_name
        self.input_resolution = MODEL_RESOLUTION[model_name]
        self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.5, 0.5, 0.5])[None, :, None, None], persistent=False)

    @classmethod
    def load(cls, hub_repository: Path, checkpoint: Path, model_name: str) -> "MidasDepthModel":
        if model_name not in MODEL_TYPES:
            raise ValueError(f"Unsupported MiDaS model {model_name!r}; choose from {sorted(MODEL_TYPES)}")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        LOGGER.info("Loading %s from %s", model_name, checkpoint)
        model = torch.hub.load(str(hub_repository), MODEL_TYPES[model_name], source="local", pretrained=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        return cls(model, model_name)

    def preprocess(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Expected RGB tensor Bx3xHxW, got {tuple(rgb.shape)}")
        height, width = rgb.shape[-2:]
        if "swin" in self.model_name:
            # MiDaS' Swin reassembly layers use a fixed square patch grid.
            new_height = new_width = self.input_resolution
        else:
            scale = self.input_resolution / min(height, width)
            new_height = max(32, round(height * scale / 32) * 32)
            new_width = max(32, round(width * scale / 32) * 32)
        resized = F.interpolate(rgb, (new_height, new_width), mode="bicubic", align_corners=False, antialias=True)
        return (resized - self.mean) / self.std

    def forward(self, rgb: torch.Tensor, return_features: bool = True) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        inputs = self.preprocess(rgb)
        features = tuple(self.model.forward_transformer(self.model.pretrained, inputs))
        layer_1, layer_2, layer_3, layer_4 = features
        scratch = self.model.scratch
        layer_1 = scratch.layer1_rn(layer_1)
        layer_2 = scratch.layer2_rn(layer_2)
        layer_3 = scratch.layer3_rn(layer_3)
        layer_4 = scratch.layer4_rn(layer_4)
        path_4 = scratch.refinenet4(layer_4, size=layer_3.shape[2:])
        path_3 = scratch.refinenet3(path_4, layer_3, size=layer_2.shape[2:])
        path_2 = scratch.refinenet2(path_3, layer_2, size=layer_1.shape[2:])
        path_1 = scratch.refinenet1(path_2, layer_1)
        depth = scratch.output_conv(path_1).squeeze(1)
        depth = F.interpolate(depth[:, None], rgb.shape[-2:], mode="bicubic", align_corners=False)[:, 0]
        LOGGER.debug("MiDaS %s input=%s depth=%s features=%s", self.model_name, tuple(inputs.shape), tuple(depth.shape), [tuple(x.shape) for x in features])
        return depth, features if return_features else ()
