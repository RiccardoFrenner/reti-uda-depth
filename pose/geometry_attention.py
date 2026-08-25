"""DFormerv2-inspired relative-depth priors for Swin window attention."""

from __future__ import annotations

import torch
from torch import nn

class GeometryWindowPrior(nn.Module):
    """Build per-head depth/spatial logit decay for flattened Swin windows."""

    def __init__(self, num_heads: int, window_size: int, include_spatial: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.include_spatial = include_spatial
        self.strength = nn.Parameter(torch.zeros(num_heads))
        coordinates = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"), dim=-1).reshape(-1, 2).float()
        spatial = torch.cdist(coordinates, coordinates, p=2) / max((2 * (window_size - 1) ** 2) ** 0.5, 1)
        self.register_buffer("spatial_distance", spatial, persistent=False)

    def forward(self, depth_windows: torch.Tensor, reliability_windows: torch.Tensor | None = None) -> torch.Tensor:
        if depth_windows.ndim == 3 and depth_windows.shape[-1] == 1:
            depth_windows = depth_windows[..., 0]
        expected = self.window_size**2
        if depth_windows.ndim != 2 or depth_windows.shape[1] != expected:
            raise ValueError(f"Expected depth windows shaped nWx{expected}, got {tuple(depth_windows.shape)}")
        if not torch.isfinite(depth_windows).all():
            raise FloatingPointError("Geometry depth windows contain non-finite values")
        # DepthInputAdapter robustly normalizes once per image before Swin.
        # Re-normalizing each window would destroy cross-window scale consistency.
        normalized = depth_windows.clamp(0, 1)
        distance = (normalized[:, :, None] - normalized[:, None, :]).abs()
        if self.include_spatial:
            distance = distance + self.spatial_distance.to(distance.dtype)
        if reliability_windows is not None:
            if reliability_windows.shape != depth_windows.shape:
                raise ValueError(
                    f"Reliability windows {tuple(reliability_windows.shape)} do not match depth {tuple(depth_windows.shape)}"
                )
            reliability = reliability_windows.clamp(0, 1)
            pair_reliability = torch.minimum(reliability[:, :, None], reliability[:, None, :])
            distance = distance * pair_reliability
        return -self.strength.view(1, -1, 1, 1).to(distance.dtype) * distance[:, None]


def apply_geometry_to_logits(logits: torch.Tensor, prior: torch.Tensor | None) -> torch.Tensor:
    """Apply optional geometry bias; ``None`` is bitwise baseline-equivalent."""
    if prior is None:
        return logits
    if prior.shape != logits.shape:
        if prior.shape[0] != logits.shape[0] or prior.shape[-2:] != logits.shape[-2:] or prior.shape[1] not in (1, logits.shape[1]):
            raise ValueError(f"Geometry prior {tuple(prior.shape)} is incompatible with logits {tuple(logits.shape)}")
    return logits + prior.to(device=logits.device, dtype=logits.dtype)
