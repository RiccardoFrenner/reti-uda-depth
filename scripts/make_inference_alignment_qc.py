"""Render the exact transformed RGB/depth/pose tensors entering Swin."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

from research.depth_udapose.depth.midas import MidasDepthModel
from research.depth_udapose.integration.factory import _load_retinex
from research.depth_udapose.integration.model import DepthInputAdapter

ROOT = Path(__file__).resolve().parents[3]
UDAPOSE = ROOT / "external" / "UDAPose"
sys.path.insert(0, str(UDAPOSE))

from datasets.exlpose import build as build_exlpose  # noqa: E402
from util.misc import nested_tensor_from_tensor_list  # noqa: E402

HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
DEPTH_INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
DEPTH_ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
RETINEX_ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/ggretinex-lolreal.pt")
OUTPUT = ROOT / "research" / "depth_udapose" / "results" / "inference_alignment_qc.png"


def draw_keypoints(axis, annotations: list[dict], scale_x: float, scale_y: float) -> None:
    for annotation in annotations:
        person = np.asarray(annotation["keypoints"], dtype=np.float32).reshape(-1, 3)
        visible = person[:, 2] > 0
        axis.scatter(person[visible, 0] * scale_x, person[visible, 1] * scale_y, s=8, c="lime", edgecolors="black", linewidths=0.3)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_exlpose(
        "val",
        SimpleNamespace(exlpose_path=str(UDAPOSE / "data" / "ExLPose"), masks=False, stage="ll", use_ella=False),
    )
    image, target = dataset[0]
    image_id = int(target["image_id"].item())
    annotations = dataset.coco.loadAnns(dataset.coco.getAnnIds(imgIds=image_id))
    samples = nested_tensor_from_tensor_list([image]).to(device)
    student = MidasDepthModel.load(HUB, DEPTH_INITIAL, "dpt_swin2_base_384")
    state = torch.load(DEPTH_ADAPTED, map_location="cpu", weights_only=False)
    student.load_state_dict(state["model"], strict=True)
    enhancer = _load_retinex(
        Path("/mnt/lexar4tb/depth_udapose/external/Retinexformer"),
        Path("/mnt/lexar4tb/depth_udapose/external/retinexformer_weights/LOL_v2_real.pth"),
        RETINEX_ADAPTED,
    )
    adapter = DepthInputAdapter(student, enhancer, freeze_depth=True, geometry_enabled=True).to(device).eval()
    with torch.inference_mode():
        augmented = adapter(samples)
    mean = adapter.pose_mean[0].cpu()
    std = adapter.pose_std[0].cpu()
    low = (samples.tensors[0].cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    enhanced = (augmented.tensors[0].cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    depth = augmented.depth[0, 0].float().cpu().numpy()
    grad_y, grad_x = np.gradient(depth)
    gradient = np.hypot(grad_x, grad_y)
    gradient /= max(float(np.quantile(gradient, 0.99)), 1e-6)
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    axes[0].imshow(low)
    axes[0].set_title("Exact transformed LL input")
    axes[1].imshow(depth, cmap="turbo", vmin=0, vmax=1)
    axes[1].set_title("Aligned scalar student depth")
    axes[2].imshow(enhanced)
    axes[2].set_title("Exact Retinex→Swin RGB")
    axes[3].imshow(enhanced)
    axes[3].imshow(np.clip(gradient, 0, 1), cmap="magma", alpha=0.45, vmin=0, vmax=1)
    original_height, original_width = (int(value) for value in target["orig_size"])
    draw_keypoints(axes[3], annotations, low.shape[1] / original_width, low.shape[0] / original_height)
    axes[3].set_title("Depth edges + transformed GT")
    for axis in axes:
        axis.axis("off")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
