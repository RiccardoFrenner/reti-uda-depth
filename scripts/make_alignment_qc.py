"""Create a small source/synthetic/depth/annotation alignment QC panel."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from research.depth_udapose.depth.normalization import robust_normalize_depth

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "exlpose" / "ExLPose" / "ExLPose"
ANNOTATIONS = ROOT / "data" / "exlpose" / "Annotations" / "Annotations" / "ExLPose" / "ExLPose_train_WL.json"
SYNTHETIC = Path("/mnt/lexar4tb/depth_udapose/udapose_synthetic/extracted/images")
CACHE = Path("/mnt/lexar4tb/depth_udapose/pseudo_depth/paired_real_proxy")
OUTPUT = ROOT / "research" / "depth_udapose" / "results" / "qc_teacher"


def overlap(boxes: list[list[float]]) -> float:
    best = 0.0
    for left_index, left in enumerate(boxes):
        lx1, ly1, lw, lh = left
        for right in boxes[left_index + 1 :]:
            rx1, ry1, rw, rh = right
            intersection = max(0, min(lx1 + lw, rx1 + rw) - max(lx1, rx1)) * max(0, min(ly1 + lh, ry1 + rh) - max(ly1, ry1))
            union = lw * lh + rw * rh - intersection
            best = max(best, intersection / union if union else 0)
    return best


def selections(data: dict) -> dict[str, int]:
    annotations: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        if annotation.get("num_keypoints", 0):
            annotations.setdefault(int(annotation["image_id"]), []).append(annotation)
    images = {int(image["id"]): image for image in data["images"]}
    available = {image_id for image_id in images if (CACHE / f"{image_id:06d}.npz").is_file()}
    if not available:
        raise FileNotFoundError("No cached teacher depth is available")
    score = {}
    for image_id in available:
        items = annotations.get(image_id, [])
        if not items:
            continue
        image = images[image_id]
        fraction = [item["bbox"][2] * item["bbox"][3] / (image["width"] * image["height"]) for item in items]
        score[image_id] = {"large_person": max(fraction), "small_person": -min(fraction), "overlap": overlap([item["bbox"] for item in items]), "crowded": len(items)}
    chosen, used = {}, set()
    for category in ("large_person", "small_person", "overlap", "crowded"):
        for image_id in sorted(score, key=lambda key: score[key][category], reverse=True):
            if image_id not in used:
                chosen[category], used = image_id, used | {image_id}
                break
    return chosen


def draw_pose(axis, annotations: list[dict], scale_x: float, scale_y: float) -> None:
    for annotation in annotations:
        points = np.asarray(annotation["keypoints"], dtype=np.float32).reshape(-1, 3)
        visible = points[:, 2] > 0
        axis.scatter(points[visible, 0] * scale_x, points[visible, 1] * scale_y, s=8, c="lime", edgecolors="black", linewidths=0.3)


def main() -> None:
    data = json.loads(ANNOTATIONS.read_text())
    image_by_id = {int(image["id"]): image for image in data["images"]}
    annotations: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        annotations.setdefault(int(annotation["image_id"]), []).append(annotation)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = ["# Teacher depth and alignment QC", "", "Panels show `official synthetic | well-lit source | raw scalar depth visualization | depth-gradient overlay + transformed GT`. Colormaps are display-only.", ""]
    for category, image_id in selections(data).items():
        source_info = image_by_id[image_id]
        source = np.asarray(Image.open(DATA / source_info["file_name"]).convert("RGB"))
        variants = sorted((SYNTHETIC / str(image_id)).glob("stylized_extreme_*.webp")) or sorted((SYNTHETIC / str(image_id)).glob("*.webp"))
        synthetic = np.asarray(Image.open(variants[0]).convert("RGB"))
        with np.load(CACHE / f"{image_id:06d}.npz") as archive:
            raw = torch.from_numpy(archive["depth"].astype(np.float32))[None, None]
        aligned = F.interpolate(raw, synthetic.shape[:2], mode="bilinear", align_corners=False)[0, 0]
        normalized = robust_normalize_depth(aligned[None, None])[0, 0].numpy()
        grad_y, grad_x = np.gradient(normalized)
        gradient = np.hypot(grad_x, grad_y)
        gradient /= max(float(np.quantile(gradient, 0.99)), 1e-6)
        figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
        axes[0].imshow(synthetic)
        axes[0].set_title(f"Synthetic ({synthetic.shape[1]}×{synthetic.shape[0]})")
        axes[1].imshow(source)
        axes[1].set_title(f"Well-lit ({source.shape[1]}×{source.shape[0]})")
        axes[2].imshow(normalized, cmap="turbo", vmin=0, vmax=1)
        axes[2].set_title("Teacher relative inverse depth")
        axes[3].imshow(synthetic)
        axes[3].imshow(np.clip(gradient, 0, 1), cmap="magma", alpha=0.45, vmin=0, vmax=1)
        draw_pose(axes[3], annotations[image_id], synthetic.shape[1] / source_info["width"], synthetic.shape[0] / source_info["height"])
        axes[3].set_title("Depth edges + transformed GT")
        for axis in axes:
            axis.axis("off")
        destination = OUTPUT / f"{category}_{image_id}.png"
        figure.savefig(destination, dpi=140)
        plt.close(figure)
        report.extend([f"## {category.replace('_', ' ').title()} — source {image_id}", "", f"![{category} depth alignment QC]({destination.name})", ""])
    (OUTPUT / "QC.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
