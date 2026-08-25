"""Composable depth -> RetinexFormer -> geometry-aware UDAPose pipeline."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch
from torch import nn

from ..depth.normalization import robust_normalize_depth

LOGGER = logging.getLogger(__name__)


class DepthAugmentedPoseModel(nn.Module):
    """Wrap the existing ED-Pose/UDAPose model without changing its decoder.

    Official ExLPose normalization is inverted before depth/enhancement and
    restored before the Swin backbone. The scalar depth remains aligned with
    the exact padded tensor consumed by Swin.
    """

    def __init__(self, pose_model: nn.Module, depth_model: nn.Module, enhancer: nn.Module | None = None) -> None:
        super().__init__()
        self.pose_model = pose_model
        self.depth_model = depth_model
        self.enhancer = enhancer
        self.register_buffer("pose_mean", torch.tensor([0.3457, 0.3460, 0.3463])[None, :, None, None], persistent=False)
        self.register_buffer("pose_std", torch.tensor([0.1477, 0.1482, 0.1483])[None, :, None, None], persistent=False)

    def forward(self, samples, targets=None):
        if not hasattr(samples, "tensors") or not hasattr(samples, "mask"):
            raise TypeError("DepthAugmentedPoseModel expects UDAPose's collated NestedTensor")
        rgb = (samples.tensors * self.pose_std + self.pose_mean).clamp(0, 1)
        raw_depth, depth_features = self.depth_model(rgb, return_features=True)
        if self.enhancer is not None:
            rgb = self.enhancer(rgb, depth_features).clamp(0, 1)
        pose_input = (rgb - self.pose_mean) / self.pose_std
        augmented = type(samples)(pose_input, samples.mask)
        augmented.depth = robust_normalize_depth(raw_depth, ~samples.mask)[:, None]
        LOGGER.debug("Combined RGB=%s depth=%s mask=%s", tuple(pose_input.shape), tuple(augmented.depth.shape), tuple(samples.mask.shape))
        return self.pose_model(augmented, targets)

    def freeze_depth(self, frozen: bool = True) -> None:
        for parameter in self.depth_model.parameters():
            parameter.requires_grad_(not frozen)

    def set_trainable_consumers(self, retinex: bool = True, pose: bool = True) -> None:
        if self.enhancer is not None:
            for parameter in self.enhancer.parameters():
                parameter.requires_grad_(retinex)
        for parameter in self.pose_model.parameters():
            parameter.requires_grad_(pose)


class DepthInputAdapter(nn.Module):
    """Prepare an aligned depth-carrying NestedTensor inside an EDPose model."""

    def __init__(
        self,
        depth_model: nn.Module,
        enhancer: nn.Module | None = None,
        freeze_depth: bool = True,
        geometry_enabled: bool = True,
        geometry_reliability_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.depth_model = depth_model
        self.enhancer = enhancer
        self.geometry_enabled = geometry_enabled
        self.geometry_reliability_enabled = geometry_reliability_enabled
        self.freeze_depth = freeze_depth
        self.register_buffer("pose_mean", torch.tensor([0.3457, 0.3460, 0.3463])[None, :, None, None], persistent=False)
        self.register_buffer("pose_std", torch.tensor([0.1477, 0.1482, 0.1483])[None, :, None, None], persistent=False)
        if freeze_depth:
            for parameter in self.depth_model.parameters():
                parameter.requires_grad_(False)
            self.depth_model.eval()

    def train(self, mode: bool = True):
        """Keep a frozen depth teacher deterministic during consumer training."""
        super().train(mode)
        if self.freeze_depth:
            self.depth_model.eval()
        return self

    def forward(self, samples):
        rgb = (samples.tensors * self.pose_std + self.pose_mean).clamp(0, 1)
        context = torch.no_grad() if self.freeze_depth else nullcontext()
        with context:
            raw_depth, features = self.depth_model(rgb, return_features=True)
        reliability = None
        if self.enhancer is not None:
            if self.geometry_reliability_enabled:
                rgb, reliability = self.enhancer(rgb, features, return_reliability=True)
            else:
                rgb = self.enhancer(rgb, features)
            rgb = rgb.clamp(0, 1)
        augmented = type(samples)((rgb - self.pose_mean) / self.pose_std, samples.mask)
        if self.geometry_enabled:
            augmented.depth = robust_normalize_depth(raw_depth, ~samples.mask)[:, None]
            if reliability is not None:
                augmented.depth_reliability = reliability
        return augmented
