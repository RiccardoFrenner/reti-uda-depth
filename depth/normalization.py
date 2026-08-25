"""Numerically stable normalization for relative inverse-depth predictions."""

from __future__ import annotations

import torch


def _flatten_valid(depth: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if depth.ndim == 3:
        depth = depth[:, None]
    if depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError(f"Expected depth shaped Bx1xHxW or BxHxW, got {tuple(depth.shape)}")
    valid = torch.isfinite(depth)
    if mask is not None:
        if mask.ndim == 3:
            mask = mask[:, None]
        if mask.shape != depth.shape:
            raise ValueError(f"Mask {tuple(mask.shape)} does not match depth {tuple(depth.shape)}")
        valid &= mask.bool()
    return depth.flatten(1), valid.flatten(1)


def robust_normalize_depth(
    depth: torch.Tensor,
    mask: torch.Tensor | None = None,
    lower_quantile: float = 0.02,
    upper_quantile: float = 0.98,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map each relative inverse-depth map to [0, 1] using robust quantiles.

    The operation preserves ordering and makes MiDaS' arbitrary per-image scale and
    shift suitable for geometry distances. Invalid/padded pixels become zero.
    """
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Depth quantiles must satisfy 0 <= lower < upper <= 1")
    original_ndim = depth.ndim
    flat, valid = _flatten_valid(depth, mask)
    output = torch.zeros_like(flat)
    for index in range(flat.shape[0]):
        values = flat[index, valid[index]]
        if values.numel() == 0:
            continue
        bounds = torch.quantile(values.float(), torch.tensor([lower_quantile, upper_quantile], device=values.device))
        scale = (bounds[1] - bounds[0]).clamp_min(eps)
        output[index] = ((flat[index] - bounds[0].to(flat.dtype)) / scale.to(flat.dtype)).clamp(0, 1)
        output[index, ~valid[index]] = 0
    output = output.view(depth.shape if original_ndim == 4 else (depth.shape[0], *depth.shape[-2:]))
    return output


def median_mad_normalize(depth: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Robust z-normalize relative depth per image using median absolute deviation."""
    original_ndim = depth.ndim
    flat, valid = _flatten_valid(depth, mask)
    output = torch.zeros_like(flat)
    for index in range(flat.shape[0]):
        values = flat[index, valid[index]]
        if values.numel() == 0:
            continue
        median = values.float().median()
        mad = (values.float() - median).abs().median().clamp_min(eps)
        output[index] = (flat[index] - median.to(flat.dtype)) / mad.to(flat.dtype)
        output[index, ~valid[index]] = 0
    return output.view(depth.shape if original_ndim == 4 else (depth.shape[0], *depth.shape[-2:]))
