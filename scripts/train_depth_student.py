"""Adapt leakage-safe MiDaS SwinV2-B to aligned low-light inputs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from research.depth_udapose.depth.dataset import AlignedDepthDataset
from research.depth_udapose.depth.losses import RelativeDepthLoss
from research.depth_udapose.depth.midas import MidasDepthModel

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "research" / "depth_udapose" / "manifests" / "paired_real_proxy.jsonl"
SYNTHETIC = Path("/mnt/lexar4tb/depth_udapose/udapose_synthetic/extracted/images")
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
OUTPUT = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--overfit-samples", type=int, default=0)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MidasDepthModel.load(HUB, INITIAL, "dpt_swin2_base_384").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    loss_function = RelativeDepthLoss(gradient_weight=0.1)
    start_step = 0
    output = OUTPUT if not arguments.overfit_samples else OUTPUT.with_name(f"depthadapt-overfit-{arguments.overfit_samples}.pt")
    if output.is_file() and not arguments.recompute:
        state = torch.load(output, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        logging.info("Resuming at step %d", start_step)
    manifest = ROOT / "research" / "depth_udapose" / "manifests" / "official_synthetic.jsonl"
    training = AlignedDepthDataset(SYNTHETIC, manifest, split="all" if arguments.overfit_samples else "train", validation_images=1280)
    if arguments.overfit_samples:
        if arguments.overfit_samples < arguments.batch_size:
            raise ValueError("overfit-samples must be at least batch-size")
        training = Subset(training, range(arguments.overfit_samples))
    loader = DataLoader(training, batch_size=arguments.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    # BF16 has enough exponent range for DPT attention; FP16 produced invalid
    # BEiT teacher outputs in the preflight and is deliberately not used.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    step = start_step
    history = []
    progress = tqdm(total=arguments.max_steps, initial=step, desc="Depth adaptation", unit="step")
    while step < arguments.max_steps:
        for batch in loader:
            low_light = batch["low_light"].to(device, non_blocking=True)
            target = batch["target_depth"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                prediction, _ = model(low_light, return_features=False)
                losses = loss_function(prediction[:, None], target)
                loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            history.append({"step": step, "loss": float(loss.item()), **{name: float(value.item()) for name, value in losses.items()}})
            progress.update()
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if step % arguments.checkpoint_every == 0 or step == arguments.max_steps:
                checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "history": history, "config": {"initial": str(INITIAL), "manifest": str(manifest), "loss": "median-MAD SmoothL1 + 0.1 gradient", "source_regime": "official_synthetic", "overfit_samples": arguments.overfit_samples}}
                temporary = output.with_suffix(".partial.pt")
                torch.save(checkpoint, temporary)
                temporary.replace(output)
            if step >= arguments.max_steps:
                break
    progress.close()


if __name__ == "__main__":
    main()
