"""Measure paired enhancement quality and save a compact qualitative panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from research.depth_udapose.depth.dataset import AlignedEnhancementDataset
from research.depth_udapose.depth.midas import MidasDepthModel
from research.depth_udapose.scripts.train_retinex_fusion import (
    DEPTH_ADAPTED,
    DEPTH_INITIAL,
    HUB,
    MANIFEST,
    OUTPUT,
    M2_OUTPUT,
    SOURCE,
    SYNTHETIC,
    load_enhancer,
)

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research" / "depth_udapose" / "results"


def to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", action="store_true")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--reliability-gated", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth = MidasDepthModel.load(HUB, DEPTH_INITIAL, "dpt_swin2_base_384")
    depth_state = torch.load(DEPTH_ADAPTED, map_location="cpu", weights_only=False)
    depth.load_state_dict(depth_state["model"], strict=True)
    depth.requires_grad_(False).eval().to(device)
    enhancer = load_enhancer(arguments.reliability_gated)
    label = "initial"
    if not arguments.initial:
        checkpoint = arguments.checkpoint or (M2_OUTPUT if arguments.reliability_gated else OUTPUT)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model_state = state["model"]
        prefix = "depth_input_adapter.enhancer."
        if any(key.startswith(prefix) for key in model_state):
            model_state = {
                key.removeprefix(prefix): value
                for key, value in model_state.items()
                if key.startswith(prefix)
            }
        enhancer.load_state_dict(model_state, strict=True)
        progress = f"step-{state['step']}" if "step" in state else f"epoch-{state.get('epoch', 'unknown')}"
        label = f"{'m2gate' if arguments.reliability_gated else 'adapted'}-{progress}"
    enhancer.eval().to(device)
    dataset = AlignedEnhancementDataset(SYNTHETIC, SOURCE, MANIFEST, split="validation", validation_images=1280)
    dataset = Subset(dataset, range(min(arguments.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=2, num_workers=0, pin_memory=device.type == "cuda")
    l1_sum = mse_sum = 0.0
    images = 0
    panels: list[Image.Image] = []
    reliability_samples: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Retinex QC {label}"):
            low = batch["low_light"].to(device, non_blocking=True)
            target = batch["well_lit"].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                _, features = depth(low, return_features=True)
                if arguments.reliability_gated:
                    enhanced, reliability = enhancer(low, features, return_reliability=True)
                    reliability_samples.append(reliability[..., ::16, ::16].float().cpu())
                else:
                    enhanced = enhancer(low, features)
                enhanced = enhanced.clamp(0, 1)
            count = low.shape[0]
            images += count
            l1_sum += float((enhanced - target).abs().flatten(1).mean(1).sum().item())
            mse_sum += float((enhanced - target).square().flatten(1).mean(1).sum().item())
            if len(panels) < 4:
                index = 0
                items = [("synthetic", low[index])]
                if arguments.reliability_gated:
                    items.append(("reliability", reliability[index].expand(3, -1, -1)))
                items.extend((("enhanced", enhanced[index]), ("well-lit", target[index])))
                strip = Image.new("RGB", (384 * len(items), 414), "white")
                for column, (title, tensor) in enumerate(items):
                    strip.paste(to_image(tensor), (column * 384, 30))
                    ImageDraw.Draw(strip).text((column * 384 + 8, 8), title, fill="black")
                panels.append(strip)
    mse = mse_sum / images
    metrics = {
        "model": label,
        "images": images,
        "evaluation_mode": "held_out_official_synthetic_proxy",
        "l1": l1_sum / images,
        "psnr_db": -10.0 * float(np.log10(max(mse, 1e-12))),
    }
    if reliability_samples:
        reliability = torch.cat([value.flatten() for value in reliability_samples])
        quantiles = torch.quantile(reliability, torch.tensor([0.02, 0.5, 0.98]))
        metrics["reliability"] = {
            "mean": float(reliability.mean()),
            "p02": float(quantiles[0]),
            "p50": float(quantiles[1]),
            "p98": float(quantiles[2]),
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    if arguments.initial:
        suffix = "initial"
    elif arguments.reliability_gated and arguments.checkpoint:
        suffix = "m2gate_pose_epoch0"
    elif arguments.reliability_gated:
        suffix = "m2gate"
    else:
        suffix = "adapted"
    (RESULTS / f"retinex_agreement_{suffix}.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    columns = 4 if arguments.reliability_gated else 3
    canvas = Image.new("RGB", (384 * columns, 414 * len(panels)), "white")
    for row, panel in enumerate(panels):
        canvas.paste(panel, (0, row * 414))
    canvas.save(RESULTS / f"retinex_qc_{suffix}.png")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
