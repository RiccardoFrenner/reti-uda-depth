from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "external" / "UDAPose"))

from util.misc import NestedTensor  # noqa: E402

SPEC = importlib.util.spec_from_file_location("depth_udapose_swin", ROOT / "external" / "UDAPose" / "models" / "edpose" / "backbones" / "swin_transformer.py")
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
SwinTransformer = MODULE.SwinTransformer


def _model() -> SwinTransformer:
    model = SwinTransformer(
        pretrain_img_size=56,
        patch_size=4,
        embed_dim=24,
        depths=[1, 1, 1, 1],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        drop_path_rate=0,
        out_indices=(0, 1, 2, 3),
        use_checkpoint=True,
    )
    model.eval()
    return model


def test_neutral_depth_path_matches_baseline_and_reaches_geometry_parameters() -> None:
    torch.manual_seed(4)
    model = _model()
    image = torch.randn(1, 3, 56, 56)
    mask = torch.zeros(1, 56, 56, dtype=torch.bool)
    baseline = model(NestedTensor(image, mask))
    augmented_input = NestedTensor(image, mask)
    augmented_input.depth = torch.rand(1, 1, 56, 56)
    augmented = model(augmented_input)
    for key in baseline:
        torch.testing.assert_close(augmented[key].tensors, baseline[key].tensors, rtol=0, atol=0)
    sum(value.tensors.sum() for value in augmented.values()).backward()
    gradients = [block.attn.geometry.strength.grad for layer in model.layers for block in layer.blocks]
    assert all(gradient is not None and gradient.abs().sum() > 0 for gradient in gradients)


def test_zero_reliability_restores_visual_swin_with_active_geometry() -> None:
    torch.manual_seed(5)
    model = _model()
    for layer in model.layers:
        for block in layer.blocks:
            block.attn.geometry.strength.data.fill_(1)
    image = torch.randn(1, 3, 56, 56)
    mask = torch.zeros(1, 56, 56, dtype=torch.bool)
    baseline = model(NestedTensor(image, mask))

    suppressed_input = NestedTensor(image, mask)
    suppressed_input.depth = torch.rand(1, 1, 56, 56)
    suppressed_input.depth_reliability = torch.zeros(1, 1, 56, 56)
    suppressed = model(suppressed_input)
    for key in baseline:
        torch.testing.assert_close(suppressed[key].tensors, baseline[key].tensors, rtol=0, atol=0)

    active_input = NestedTensor(image, mask)
    active_input.depth = suppressed_input.depth
    active_input.depth_reliability = torch.ones(1, 1, 56, 56)
    active = model(active_input)
    assert any(not torch.equal(active[key].tensors, baseline[key].tensors) for key in baseline)
