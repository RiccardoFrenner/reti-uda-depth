from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from research.depth_udapose.fusion.retinex import DepthGuidedRetinexFormer


def _retinex_class():
    path = Path("/mnt/lexar4tb/depth_udapose/external/Retinexformer/basicsr/models/archs/RetinexFormer_arch.py")
    if not path.is_file():
        raise RuntimeError(f"Official RetinexFormer checkout is missing: {path}")
    spec = importlib.util.spec_from_file_location("official_retinexformer_arch", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RetinexFormer


def test_zero_gated_hierarchical_fusion_is_exact_retinex_baseline() -> None:
    torch.manual_seed(7)
    baseline = _retinex_class()(in_channels=3, out_channels=3, n_feat=8, stage=1, num_blocks=[1, 1, 1]).eval()
    guided = DepthGuidedRetinexFormer(baseline, depth_channels=(4, 8, 16), n_feat=8).eval()
    image = torch.rand(1, 3, 32, 32)
    depth_features = (torch.rand(1, 4, 8, 8), torch.rand(1, 8, 4, 4), torch.rand(1, 16, 2, 2))
    with torch.no_grad():
        expected = baseline(image)
        actual = guided(image, depth_features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gradients_reach_every_retinex_fusion_gate() -> None:
    baseline = _retinex_class()(in_channels=3, out_channels=3, n_feat=8, stage=1, num_blocks=[1, 1, 1])
    guided = DepthGuidedRetinexFormer(baseline, depth_channels=(4, 8, 16), n_feat=8)
    image = torch.rand(1, 3, 16, 16)
    depth_features = (torch.rand(1, 4, 4, 4), torch.rand(1, 8, 2, 2), torch.rand(1, 16, 1, 1))
    guided(image, depth_features).mean().backward()
    assert all(module.gate.grad is not None and module.gate.grad.abs() > 0 for module in guided.fusions)


def test_depth_guided_retinex_preserves_odd_input_size() -> None:
    baseline = _retinex_class()(in_channels=3, out_channels=3, n_feat=8, stage=1, num_blocks=[1, 1, 1])
    guided = DepthGuidedRetinexFormer(baseline, depth_channels=(4, 8, 16), n_feat=8).eval()
    image = torch.rand(1, 3, 31, 33)
    depth_features = (torch.rand(1, 4, 8, 9), torch.rand(1, 8, 4, 5), torch.rand(1, 16, 2, 3))
    assert guided(image, depth_features).shape == image.shape


def test_reliability_gate_is_neutral_aligned_and_trainable() -> None:
    baseline = _retinex_class()(in_channels=3, out_channels=3, n_feat=8, stage=1, num_blocks=[1, 1, 1]).eval()
    guided = DepthGuidedRetinexFormer(
        baseline, depth_channels=(4, 8, 16), n_feat=8, reliability_gated=True
    )
    image = torch.rand(1, 3, 32, 32)
    depth_features = (torch.rand(1, 4, 8, 8), torch.rand(1, 8, 4, 4), torch.rand(1, 16, 2, 2))
    expected = baseline(image)
    actual, reliability = guided(image, depth_features, return_reliability=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert reliability.shape == (1, 1, 32, 32)
    torch.testing.assert_close(reliability, torch.full_like(reliability, 0.1), atol=1e-6, rtol=0)

    for fusion in guided.fusions:
        fusion.gate.data.fill_(1)
    guided(image, depth_features).mean().backward()
    assert all(
        fusion.reliability_output.weight.grad is not None
        and fusion.reliability_output.weight.grad.abs().sum() > 0
        for fusion in guided.fusions
    )
