"""Losses for distilling arbitrary-scale relative inverse depth."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .normalization import median_mad_normalize


def _gradient_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = []
    for dimension in (-1, -2):
        pred_delta = torch.diff(prediction, dim=dimension)
        target_delta = torch.diff(target, dim=dimension)
        valid = torch.diff(mask.float(), dim=dimension).eq(0)
        valid &= torch.narrow(mask, dimension, 0, mask.shape[dimension] - 1)
        if valid.any():
            losses.append(F.smooth_l1_loss(pred_delta[valid], target_delta[valid]))
    return torch.stack(losses).mean() if losses else prediction.sum() * 0


class RelativeDepthLoss(nn.Module):
    """Robust scale/shift-invariant regression with an optional edge term."""

    def __init__(self, gradient_weight: float = 0.1) -> None:
        super().__init__()
        self.gradient_weight = gradient_weight

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if prediction.ndim == 3:
            prediction = prediction[:, None]
        if target.ndim == 3:
            target = target[:, None]
        if prediction.shape[-2:] != target.shape[-2:]:
            prediction = F.interpolate(prediction, target.shape[-2:], mode="bilinear", align_corners=False)
        valid = torch.isfinite(prediction) & torch.isfinite(target)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask[:, None]
            valid &= mask.bool()
        pred_norm = median_mad_normalize(prediction, valid)
        target_norm = median_mad_normalize(target, valid)
        regression = F.smooth_l1_loss(pred_norm[valid], target_norm[valid]) if valid.any() else prediction.sum() * 0
        gradient = _gradient_loss(pred_norm, target_norm, valid)
        return {"loss_depth_regression": regression, "loss_depth_gradient": self.gradient_weight * gradient}
