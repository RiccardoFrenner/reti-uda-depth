"""Select per-image pose successes/failures and render compact comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from research.depth_udapose.depth.midas import MidasDepthModel
from research.depth_udapose.integration.factory import _load_retinex
from research.depth_udapose.integration.model import DepthInputAdapter

ROOT = Path(__file__).resolve().parents[3]
UDAPOSE = ROOT / "external" / "UDAPose"
sys.path.insert(0, str(UDAPOSE))
from util.misc import nested_tensor_from_tensor_list  # noqa: E402

DATA = UDAPOSE / "data" / "ExLPose"
ANNOTATIONS = {"lln": "ExLPose_test_LL-N.json", "llh": "ExLPose_test_LL-H.json", "lle": "ExLPose_test_LL-E.json"}
BASELINE = ROOT / "outputs" / "udapose_b12" / "original"
RUNS = Path("/mnt/lexar4tb/depth_udapose/runs")
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
DEPTH_INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
DEPTH_ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
RETINEX_ROOT = Path("/mnt/lexar4tb/depth_udapose/external/Retinexformer")
RETINEX_INITIAL = Path("/mnt/lexar4tb/depth_udapose/external/retinexformer_weights/LOL_v2_real.pth")
RETINEX_ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/ggretinex-lolreal.pt")


def group_predictions(path: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for prediction in json.loads(path.read_text()):
        grouped[int(prediction["image_id"])].append(prediction)
    return grouped


def image_error(annotations: list[dict], predictions: list[dict]) -> float:
    candidates = [prediction for prediction in predictions if float(prediction["scores"]) >= 0.05]
    errors = []
    for annotation in annotations:
        truth = np.asarray(annotation["keypoints"], dtype=np.float32).reshape(-1, 3)
        visible = truth[:, 2] > 0
        if not visible.any() or not candidates:
            errors.append(2.0)
            continue
        scale = max(float(annotation["bbox"][2] * annotation["bbox"][3]) ** 0.5, 1.0)
        errors.append(
            min(
                float(np.linalg.norm(np.asarray(candidate["keypoints"], dtype=np.float32).reshape(-1, 3)[visible, :2] - truth[visible, :2], axis=1).mean() / scale)
                for candidate in candidates
            )
        )
    return float(np.mean(errors)) if errors else 2.0


def selected_ids(data: dict, baseline: dict[int, list[dict]], augmented: dict[int, list[dict]]) -> tuple[int, int]:
    annotations: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        if annotation.get("num_keypoints", 0):
            annotations[int(annotation["image_id"])].append(annotation)
    deltas = {
        image_id: image_error(items, baseline.get(image_id, [])) - image_error(items, augmented.get(image_id, []))
        for image_id, items in annotations.items()
    }
    return max(deltas, key=deltas.get), min(deltas, key=deltas.get)


def resize_for_eval(image: Image.Image) -> Image.Image:
    width, height = image.size
    scale = 800.0 / min(width, height)
    if max(width, height) * scale > 1333:
        scale = 1333.0 / max(width, height)
    return image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)


def draw_pose(axis, entries: list[dict], color: str, score_threshold: float = 0.1) -> None:
    for entry in sorted(entries, key=lambda item: float(item.get("scores", 1)), reverse=True)[:8]:
        if float(entry.get("scores", 1)) < score_threshold:
            continue
        points = np.asarray(entry["keypoints"], dtype=np.float32).reshape(-1, 3)
        visible = points[:, 2] > 0.05
        axis.scatter(points[visible, 0], points[visible, 1], s=9, c=color, edgecolors="black", linewidths=0.3)
        if "boxes" in entry:
            x1, y1, x2, y2 = entry["boxes"]
            axis.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="ggretinex+gsa-swin")
    arguments = parser.parse_args()
    output = ROOT / "research" / "depth_udapose" / "results" / "pose_failure_panels"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student = MidasDepthModel.load(HUB, DEPTH_INITIAL, "dpt_swin2_base_384")
    student.load_state_dict(torch.load(DEPTH_ADAPTED, map_location="cpu", weights_only=False)["model"], strict=True)
    enhancer = _load_retinex(RETINEX_ROOT, RETINEX_INITIAL, RETINEX_ADAPTED)
    adapter = DepthInputAdapter(student, enhancer, freeze_depth=True, geometry_enabled=True).to(device).eval()
    report = ["# Pose success/failure panels", "", "Images are selected by the change in mean normalized visible-keypoint error, independently within each difficulty subset.", ""]
    for stage, annotation_name in ANNOTATIONS.items():
        data = json.loads((DATA / "Annotations" / annotation_name).read_text())
        image_by_id = {int(image["id"]): image for image in data["images"]}
        annotations: dict[int, list[dict]] = defaultdict(list)
        for annotation in data["annotations"]:
            annotations[int(annotation["image_id"])].append(annotation)
        baseline = group_predictions(BASELINE / stage / "exlpose_predictions.json")
        augmented = group_predictions(RUNS / arguments.variant / stage / "exlpose_predictions.json")
        success, failure = selected_ids(data, baseline, augmented)
        for label, image_id in (("success", success), ("failure", failure)):
            info = image_by_id[image_id]
            raw_image = Image.open(DATA / info["file_name"]).convert("RGB")
            transformed = resize_for_eval(raw_image)
            rgb = torch.from_numpy(np.asarray(transformed, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
            normalized = (rgb - adapter.pose_mean[0].cpu()) / adapter.pose_std[0].cpu()
            samples = nested_tensor_from_tensor_list([normalized]).to(device)
            with torch.inference_mode():
                result = adapter(samples)
            enhanced = (result.tensors[0].cpu() * adapter.pose_std[0].cpu() + adapter.pose_mean[0].cpu()).clamp(0, 1).permute(1, 2, 0).numpy()
            depth = result.depth[0, 0].float().cpu().numpy()
            grad_y, grad_x = np.gradient(depth)
            gradient = np.hypot(grad_x, grad_y)
            gradient /= max(float(np.quantile(gradient, 0.99)), 1e-6)
            raw = np.asarray(raw_image)
            figure, axes = plt.subplots(1, 7, figsize=(24, 4), constrained_layout=True)
            axes[0].imshow(raw); axes[0].set_title(f"{stage.upper()} input")
            axes[1].imshow(depth, cmap="turbo", vmin=0, vmax=1); axes[1].set_title("Student depth")
            axes[2].imshow(np.asarray(transformed)); axes[2].imshow(np.clip(gradient, 0, 1), cmap="magma", alpha=0.5); axes[2].set_title("Depth gradient")
            axes[3].imshow(enhanced); axes[3].set_title("Depth-Retinex")
            axes[4].imshow(raw); draw_pose(axes[4], baseline.get(image_id, []), "orange"); axes[4].set_title("Released UDAPose")
            axes[5].imshow(raw); draw_pose(axes[5], augmented.get(image_id, []), "cyan"); axes[5].set_title("Depth augmented")
            axes[6].imshow(raw); draw_pose(axes[6], annotations[image_id], "lime", 0); axes[6].set_title("Ground truth")
            for axis in axes:
                axis.axis("off")
            destination = output / f"{stage}_{label}_{image_id}.png"
            figure.savefig(destination, dpi=130)
            plt.close(figure)
            report.extend([f"## {stage.upper()} {label} — image {image_id}", "", f"![{stage} {label}]({destination.name})", ""])
    (output / "QC.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
