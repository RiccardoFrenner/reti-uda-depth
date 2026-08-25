"""Visualize adapted low-light depth on person-scale diagnostic examples."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from research.depth_udapose.depth.midas import MidasDepthModel
from research.depth_udapose.depth.normalization import robust_normalize_depth
from research.depth_udapose.scripts.make_alignment_qc import ANNOTATIONS, CACHE, DATA, SYNTHETIC, draw_pose, selections

ROOT = Path(__file__).resolve().parents[3]
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
OUTPUT = ROOT / "research" / "depth_udapose" / "results" / "qc_student"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MidasDepthModel.load(HUB, INITIAL, "dpt_swin2_base_384")
    state = torch.load(ADAPTED, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    data = json.loads(ANNOTATIONS.read_text())
    image_by_id = {int(image["id"]): image for image in data["images"]}
    annotations: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        annotations.setdefault(int(annotation["image_id"]), []).append(annotation)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = ["# Adapted student depth QC", "", "All depth maps are scalar relative inverse depth with the same robust display normalization; colormaps are visualization-only.", ""]
    for category, image_id in selections(data).items():
        source_info = image_by_id[image_id]
        variants = sorted((SYNTHETIC / str(image_id)).glob("stylized_extreme_*.webp")) or sorted((SYNTHETIC / str(image_id)).glob("*.webp"))
        synthetic_image = Image.open(variants[0]).convert("RGB")
        synthetic = np.asarray(synthetic_image)
        rgb = torch.from_numpy(np.asarray(synthetic_image, dtype=np.float32).copy()).permute(2, 0, 1)[None].to(device) / 255.0
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            prediction, _ = model(rgb, return_features=False)
        with np.load(CACHE / f"{image_id:06d}.npz") as archive:
            teacher = torch.from_numpy(archive["depth"].astype(np.float32))[None, None]
        teacher = F.interpolate(teacher, synthetic.shape[:2], mode="bilinear", align_corners=False)
        teacher_normalized = robust_normalize_depth(teacher)[0, 0].numpy()
        student_normalized = robust_normalize_depth(prediction[:, None].float())[0, 0].cpu().numpy()
        grad_y, grad_x = np.gradient(student_normalized)
        gradient = np.hypot(grad_x, grad_y)
        gradient /= max(float(np.quantile(gradient, 0.99)), 1e-6)
        figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
        axes[0].imshow(synthetic)
        axes[0].set_title("Synthetic low-light")
        draw_pose(axes[0], annotations[image_id], synthetic.shape[1] / source_info["width"], synthetic.shape[0] / source_info["height"])
        axes[1].imshow(teacher_normalized, cmap="turbo", vmin=0, vmax=1)
        axes[1].set_title("Well-lit BEiT-L teacher")
        axes[2].imshow(student_normalized, cmap="turbo", vmin=0, vmax=1)
        axes[2].set_title("Adapted low-light student")
        axes[3].imshow(synthetic)
        axes[3].imshow(np.clip(gradient, 0, 1), cmap="magma", alpha=0.5, vmin=0, vmax=1)
        draw_pose(axes[3], annotations[image_id], synthetic.shape[1] / source_info["width"], synthetic.shape[0] / source_info["height"])
        axes[3].set_title("Student edges + transformed GT")
        for axis in axes:
            axis.axis("off")
        destination = OUTPUT / f"{category}_{image_id}.png"
        figure.savefig(destination, dpi=140)
        plt.close(figure)
        report.extend([f"## {category.replace('_', ' ').title()} — source {image_id}", "", f"![{category} student depth QC]({destination.name})", ""])
    (OUTPUT / "QC.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
