"""Cache raw well-lit MiDaS pseudo-depth once per source image."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from research.depth_udapose.depth.manifest import read_manifest
from research.depth_udapose.depth.midas import MidasDepthModel

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "research" / "depth_udapose" / "manifests" / "paired_real_proxy.jsonl"
DATASET = ROOT / "data" / "exlpose" / "ExLPose" / "ExLPose"
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
CHECKPOINT = Path("/mnt/corsair/models/depth/dpt_beit_large_512.pt")


def load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MidasDepthModel.load(HUB, CHECKPOINT, "dpt_beit_large_512").to(device)
    model.eval()
    pairs = read_manifest(MANIFEST)
    if arguments.limit is not None:
        pairs = pairs[: arguments.limit]
    for pair in tqdm(pairs, desc="Teacher pseudo-depth", unit="image"):
        destination = Path(pair.depth)
        if destination.is_file() and not arguments.recompute:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        rgb = load_rgb(DATASET / pair.well_lit, device)
        # BEiT-L/512 is not numerically safe under FP16 on the current stack.
        # Teacher generation is offline, so preserve depth quality with FP32.
        with torch.inference_mode():
            depth, _ = model(rgb, return_features=False)
        raw = depth[0].float().cpu().numpy()
        if not np.isfinite(raw).all() or np.ptp(raw) <= 1e-6:
            raise FloatingPointError(f"Invalid teacher depth for {pair.well_lit}: finite={np.isfinite(raw).mean():.4f}, range={np.ptp(raw)}")
        metadata = json.dumps({"model": model.model_name, "semantics": "relative_inverse_depth", "source": pair.well_lit, "height": raw.shape[0], "width": raw.shape[1]})
        temporary = destination.with_suffix(destination.suffix + ".partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, depth=raw.astype(np.float16), metadata=np.array(metadata))
        temporary.replace(destination)


if __name__ == "__main__":
    main()
