"""GG-LLERF-style hierarchical fusion around an official RetinexFormer."""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch.nn import functional as F

LOGGER = logging.getLogger(__name__)


class ChannelCrossAttention(nn.Module):
    """Memory-efficient cross-domain attention with optional reliability gating."""

    def __init__(self, image_channels: int, depth_channels: int, heads: int = 4, reliability_gated: bool = False) -> None:
        super().__init__()
        if image_channels % heads:
            raise ValueError("image_channels must be divisible by heads")
        self.heads = heads
        self.norm_image = nn.GroupNorm(1, image_channels)
        self.norm_depth = nn.GroupNorm(1, depth_channels)
        self.query = nn.Conv2d(image_channels, image_channels, 1, bias=False)
        self.key_value = nn.Conv2d(depth_channels, image_channels * 2, 1, bias=False)
        self.output = nn.Conv2d(image_channels, image_channels, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.reliability_gated = reliability_gated
        if reliability_gated:
            hidden = max(image_channels // 4, 8)
            self.reliability_image = nn.Conv2d(image_channels, hidden, 1)
            self.reliability_depth = nn.Conv2d(depth_channels, hidden, 1)
            self.reliability_output = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(self.reliability_output.weight)
            nn.init.constant_(self.reliability_output.bias, -2.1972246)  # sigmoid = 0.1

    def forward(self, image: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        depth = F.interpolate(depth, image.shape[-2:], mode="bilinear", align_corners=False)
        batch, channels, height, width = image.shape
        head_channels = channels // self.heads
        query = self.query(self.norm_image(image)).reshape(batch, self.heads, head_channels, height * width)
        key, value = self.key_value(self.norm_depth(depth)).chunk(2, dim=1)
        key = key.reshape(batch, self.heads, head_channels, height * width)
        value = value.reshape(batch, self.heads, head_channels, height * width)
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)
        attention = torch.matmul(query, key.transpose(-2, -1)).softmax(dim=-1)
        fused = torch.matmul(attention, value).reshape(batch, channels, height, width)
        if self.reliability_gated:
            reliability = torch.sigmoid(
                self.reliability_output(
                    F.gelu(self.reliability_image(self.norm_image(image)) + self.reliability_depth(self.norm_depth(depth)))
                )
            )
        else:
            reliability = image.new_ones((batch, 1, height, width))
        return image + self.gate * reliability * self.output(fused), reliability


class DepthGuidedRetinexFormer(nn.Module):
    """Run the official stage-1 RetinexFormer with depth fusion at three scales.

    The wrapped model remains checkpoint-compatible. With all fusion gates at
    their zero initialization this module is exactly the baseline computation.
    """

    def __init__(
        self,
        baseline: nn.Module,
        depth_channels: tuple[int, int, int],
        n_feat: int = 40,
        reliability_gated: bool = False,
    ) -> None:
        super().__init__()
        if getattr(baseline, "stage", None) != 1:
            raise ValueError("The first experiment supports official stage=1 RetinexFormer only")
        self.baseline = baseline
        self.reliability_gated = reliability_gated
        self.fusions = nn.ModuleList(
            [
                ChannelCrossAttention(n_feat, depth_channels[0], reliability_gated=reliability_gated),
                ChannelCrossAttention(n_feat * 2, depth_channels[1], reliability_gated=reliability_gated),
                ChannelCrossAttention(n_feat * 4, depth_channels[2], reliability_gated=reliability_gated),
            ]
        )

    def forward(
        self,
        image: torch.Tensor,
        depth_features: tuple[torch.Tensor, ...],
        return_reliability: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if len(depth_features) < 3:
            raise ValueError("Retinex fusion needs at least three hierarchical depth features")
        original_height, original_width = image.shape[-2:]
        pad_height = (-original_height) % 4
        pad_width = (-original_width) % 4
        if pad_height or pad_width:
            image = F.pad(image, (0, pad_width, 0, pad_height), mode="reflect")
        stage = self.baseline.body[0]
        denoiser = stage.denoiser
        illumination, illumination_map = stage.estimator(image)
        enhanced_input = image * illumination_map + image
        feature = denoiser.embedding(enhanced_input)
        skips, illumination_skips, reliability_maps = [], [], []
        for index, (block, down_image, down_illumination) in enumerate(denoiser.encoder_layers):
            feature = block(feature, illumination)
            feature, reliability = self.fusions[index](feature, depth_features[index])
            reliability_maps.append(reliability)
            skips.append(feature)
            illumination_skips.append(illumination)
            feature = down_image(feature)
            illumination = down_illumination(illumination)
        feature = denoiser.bottleneck(feature, illumination)
        feature, reliability = self.fusions[2](feature, depth_features[2])
        reliability_maps.append(reliability)
        for index, (upsample, fuse, block) in enumerate(denoiser.decoder_layers):
            feature = upsample(feature)
            feature = fuse(torch.cat([feature, skips[denoiser.level - 1 - index]], dim=1))
            illumination = illumination_skips[denoiser.level - 1 - index]
            feature = block(feature, illumination)
        output = denoiser.mapping(feature) + enhanced_input
        output = output[..., :original_height, :original_width]
        LOGGER.debug("Retinex image=%s depth=%s output=%s", tuple(image.shape), [tuple(x.shape) for x in depth_features], tuple(output.shape))
        if return_reliability:
            aligned = [F.interpolate(value, (original_height, original_width), mode="bilinear", align_corners=False) for value in reliability_maps]
            return output, torch.stack(aligned).mean(dim=0)
        return output
