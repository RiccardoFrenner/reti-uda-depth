"""Evaluate student/teacher agreement on the deterministic synthetic proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from research.depth_udapose.depth.dataset import AlignedDepthDataset
from research.depth_udapose.depth.losses import RelativeDepthLoss
from research.depth_udapose.depth.midas import MidasDepthModel

ROOT = Path(__file__).resolve().parents[3]
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
SYNTHETIC = Path("/mnt/lexar4tb/depth_udapose/udapose_synthetic/extracted/images")
MANIFEST = ROOT / "research" / "depth_udapose" / "manifests" / "official_synthetic.jsonl"
OUTPUT = ROOT / "research" / "depth_udapose" / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", action="store_true", help="Evaluate the unadapted initialization")
    parser.add_argument("--limit", type=int, default=128)
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MidasDepthModel.load(HUB, INITIAL, "dpt_swin2_base_384")
    label = "initial"
    if not arguments.initial:
        state = torch.load(ADAPTED, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        label = f"adapted-step-{state['step']}"
    model.to(device).eval()
    dataset = AlignedDepthDataset(SYNTHETIC, MANIFEST, split="validation", validation_images=1280)
    dataset = Subset(dataset, range(min(arguments.limit, len(dataset))))
    # Evaluation remains deterministic and works in restricted/CI contexts
    # without multiprocessing IPC permissions.
    loader = DataLoader(dataset, batch_size=2, num_workers=0, pin_memory=device.type == "cuda")
    criterion = RelativeDepthLoss(gradient_weight=1.0)
    totals = {"loss_depth_regression": 0.0, "loss_depth_gradient": 0.0}
    images = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Depth QC {label}"):
            rgb = batch["low_light"].to(device, non_blocking=True)
            target = batch["target_depth"].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                prediction, _ = model(rgb, return_features=False)
                losses = criterion(prediction[:, None], target)
            count = rgb.shape[0]
            images += count
            for name in totals:
                totals[name] += float(losses[name].item()) * count
    metrics = {"model": label, "images": images, "evaluation_mode": "held_out_official_synthetic_proxy", **{name: value / images for name, value in totals.items()}}
    metrics["total"] = metrics["loss_depth_regression"] + 0.1 * metrics["loss_depth_gradient"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / f"depth_agreement_{'initial' if arguments.initial else 'adapted'}.json"
    destination.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
