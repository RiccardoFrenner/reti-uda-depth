"""Train depth-guided RetinexFormer on paired synthetic/well-lit images."""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from research.depth_udapose.depth.dataset import AlignedEnhancementDataset
from research.depth_udapose.depth.midas import MidasDepthModel
from research.depth_udapose.fusion.retinex import DepthGuidedRetinexFormer

ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC = Path("/mnt/lexar4tb/depth_udapose/udapose_synthetic/extracted/images")
SOURCE = ROOT / "external" / "UDAPose" / "data" / "ExLPose"
MANIFEST = ROOT / "research" / "depth_udapose" / "manifests" / "official_synthetic.jsonl"
HUB = Path("/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1")
DEPTH_INITIAL = Path("/mnt/corsair/models/depth/dpt_swin2_base_384.pt")
DEPTH_ADAPTED = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
RETINEX_SOURCE = Path("/mnt/lexar4tb/depth_udapose/external/Retinexformer")
RETINEX_INITIAL = Path("/mnt/lexar4tb/depth_udapose/external/retinexformer_weights/LOL_v2_real.pth")
OUTPUT = Path("/mnt/lexar4tb/depth_udapose/checkpoints/ggretinex-lolreal.pt")
M2_OUTPUT = Path("/mnt/lexar4tb/depth_udapose/checkpoints/m2gate-retinex-lolreal.pt")


def load_enhancer(reliability_gated: bool = False) -> DepthGuidedRetinexFormer:
    architecture = RETINEX_SOURCE / "basicsr" / "models" / "archs" / "RetinexFormer_arch.py"
    spec = importlib.util.spec_from_file_location("depth_udapose_train_retinex", architecture)
    if spec is None or spec.loader is None:
        raise ImportError(architecture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    baseline = module.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    state = torch.load(RETINEX_INITIAL, map_location="cpu", weights_only=False)
    baseline.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
    enhancer = DepthGuidedRetinexFormer(
        baseline, (128, 256, 512), n_feat=40, reliability_gated=reliability_gated
    )
    if reliability_gated:
        previous = torch.load(OUTPUT, map_location="cpu", weights_only=False)
        missing, unexpected = enhancer.load_state_dict(previous["model"], strict=False)
        expected_missing = {
            f"fusions.{index}.{name}.{parameter}"
            for index in range(3)
            for name in ("reliability_image", "reliability_depth", "reliability_output")
            for parameter in ("weight", "bias")
        }
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(f"Unexpected GG→M2 checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return enhancer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--overfit-samples", type=int, default=0)
    parser.add_argument("--reliability-gated", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    depth = MidasDepthModel.load(HUB, DEPTH_INITIAL, "dpt_swin2_base_384")
    depth_state = torch.load(DEPTH_ADAPTED, map_location="cpu", weights_only=False)
    depth.load_state_dict(depth_state["model"], strict=True)
    depth.requires_grad_(False).eval().to(device)
    enhancer = load_enhancer(arguments.reliability_gated).to(device).train()
    if arguments.reliability_gated:
        enhancer.requires_grad_(False)
        reliability_parameters = []
        for fusion in enhancer.fusions:
            for module in (
                fusion.reliability_image,
                fusion.reliability_depth,
                fusion.reliability_output,
            ):
                module.requires_grad_(True)
                reliability_parameters.extend(module.parameters())
        optimizer = torch.optim.AdamW(reliability_parameters, lr=2e-3, weight_decay=1e-4)
    else:
        fusion_parameters = list(enhancer.fusions.parameters())
        fusion_ids = {id(parameter) for parameter in fusion_parameters}
        baseline_parameters = [parameter for parameter in enhancer.parameters() if id(parameter) not in fusion_ids]
        optimizer = torch.optim.AdamW(
            [{"params": baseline_parameters, "lr": 2e-5}, {"params": fusion_parameters, "lr": 2e-4}],
            weight_decay=1e-4,
        )
    start_step = 0
    base_output = M2_OUTPUT if arguments.reliability_gated else OUTPUT
    output = base_output if not arguments.overfit_samples else base_output.with_name(
        f"{'m2gate' if arguments.reliability_gated else 'ggretinex'}-overfit-{arguments.overfit_samples}.pt"
    )
    if output.is_file() and not arguments.recompute:
        state = torch.load(output, map_location="cpu", weights_only=False)
        enhancer.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        logging.info("Resuming at step %d", start_step)

    split = "all" if arguments.overfit_samples else "train"
    training = AlignedEnhancementDataset(SYNTHETIC, SOURCE, MANIFEST, split=split, validation_images=1280)
    if arguments.overfit_samples:
        training = Subset(training, range(arguments.overfit_samples))
    loader = DataLoader(training, batch_size=arguments.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    step = start_step
    history: list[dict[str, float | int]] = []
    progress = tqdm(total=arguments.max_steps, initial=step, desc="Retinex fusion", unit="step")
    while step < arguments.max_steps:
        for batch in loader:
            low_light = batch["low_light"].to(device, non_blocking=True)
            well_lit = batch["well_lit"].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                _, features = depth(low_light, return_features=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                enhanced = enhancer(low_light, features)
                loss = F.l1_loss(enhanced, well_lit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enhancer.parameters(), 1.0)
            optimizer.step()
            step += 1
            history.append({"step": step, "l1": float(loss.item())})
            progress.update()
            progress.set_postfix(l1=f"{loss.item():.4f}")
            if step % arguments.checkpoint_every == 0 or step == arguments.max_steps:
                checkpoint = {
                    "model": enhancer.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "history": history,
                    "config": {
                        "depth": str(DEPTH_ADAPTED),
                        "retinex_initial": str(RETINEX_INITIAL),
                        "manifest": str(MANIFEST),
                        "loss": "L1",
                        "baseline_lr": 2e-5,
                        "fusion_lr": 2e-4,
                        "reliability_gated": arguments.reliability_gated,
                        "gate_only": arguments.reliability_gated,
                        "reliability_lr": 2e-3 if arguments.reliability_gated else None,
                    },
                }
                temporary = output.with_suffix(".partial.pt")
                torch.save(checkpoint, temporary)
                temporary.replace(output)
            if step >= arguments.max_steps:
                break
    progress.close()


if __name__ == "__main__":
    main()
