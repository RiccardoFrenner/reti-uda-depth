from __future__ import annotations

import torch

from research.depth_udapose.depth.losses import RelativeDepthLoss
from research.depth_udapose.depth.normalization import robust_normalize_depth
from research.depth_udapose.pose.geometry_attention import GeometryWindowPrior, apply_geometry_to_logits


def test_robust_depth_normalization_is_scale_shift_invariant() -> None:
    depth = torch.arange(49, dtype=torch.float32).reshape(1, 1, 7, 7)
    expected = robust_normalize_depth(depth)
    actual = robust_normalize_depth(depth * 17.0 - 31.0)
    torch.testing.assert_close(actual, expected)


def test_relative_depth_loss_is_scale_shift_invariant() -> None:
    target = torch.linspace(0, 1, 64).reshape(1, 1, 8, 8)
    losses = RelativeDepthLoss()(target * 4 + 9, target)
    assert sum(losses.values()).item() < 1e-6


def test_neutral_geometry_is_exact_baseline_and_has_gradient() -> None:
    module = GeometryWindowPrior(num_heads=3, window_size=7)
    depth = torch.rand(2, 49)
    logits = torch.randn(2, 3, 49, 49)
    output = apply_geometry_to_logits(logits, module(depth))
    assert torch.equal(output, logits)
    output.sum().backward()
    assert module.strength.grad is not None
    assert module.strength.grad.abs().sum() > 0


def test_disabled_geometry_is_bitwise_identity() -> None:
    logits = torch.randn(2, 4, 9, 9)
    assert apply_geometry_to_logits(logits, None) is logits


def test_zero_reliability_suppresses_geometry_prior() -> None:
    module = GeometryWindowPrior(num_heads=2, window_size=3)
    module.strength.data.fill_(1)
    depth = torch.rand(2, 9)
    suppressed = module(depth, torch.zeros_like(depth))
    active = module(depth, torch.ones_like(depth))
    assert torch.count_nonzero(suppressed) == 0
    assert active.abs().sum() > 0
