"""Run staged depth-UDAPose smoke, training, and milestone evaluation."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
UDAPOSE = ROOT / "external" / "UDAPose"
CONFIG = ROOT / "research" / "depth_udapose" / "configs" / "udapose_depth.cfg.py"
ARTIFACTS = Path("/mnt/lexar4tb/depth_udapose")
CHECKPOINT = UDAPOSE / "ckpts" / "checkpoint_best_regular.pth"
STAGES = ("wl", "ll", "lln", "llh", "lle", "a7m3", "ricoh3")
VARIANTS = {
    "gsa-swin": (False, True, False),
    "ggretinex": (True, False, False),
    "ggretinex+gsa-swin": (True, True, False),
    "m2gate": (True, True, True),
    "plumbing": (False, False, False),
}


def command(action: str, variant: str, stage: str, debug: bool, epochs: int) -> list[str]:
    retinex, geometry, reliability = VARIANTS[variant]
    output = ARTIFACTS / "runs" / variant / ("train-smoke" if action == "train-smoke" else "train" if action == "train" else stage)
    initialization = CHECKPOINT
    if action == "evaluate":
        training_output = ARTIFACTS / "runs" / variant / "train"
        best = training_output / "checkpoint_best_regular.pth"
        latest = training_output / "checkpoint.pth"
        initialization = best if best.is_file() else latest
        if not initialization.is_file():
            raise FileNotFoundError(f"No trained checkpoint for {variant}: {best} or {latest}")
    result = [
        str(UDAPOSE / ".venv" / "bin" / "python"),
        "main.py",
        "-c",
        str(CONFIG),
        "--options",
        "batch_size=1",
        "num_body_points=14",
        "backbone=swin_T_224_22k",
        f"depth_retinex_enabled={retinex}",
        f"depth_geometry_enabled={geometry}",
        f"depth_reliability_gated={reliability}",
        f"depth_geometry_reliability_enabled={reliability}",
        f"epochs={epochs}",
        "--dataset_file=exlpose",
        f"--output_dir={output}",
        f"--pretrain_model_path={initialization}",
        f"--stage={stage}",
    ]
    if reliability:
        result.insert(
            result.index("--dataset_file=exlpose"),
            "depth_retinex_checkpoint=/mnt/lexar4tb/depth_udapose/checkpoints/m2gate-retinex-lolreal.pt",
        )
    if action in {"smoke", "evaluate"}:
        result.append("--eval")
    if debug:
        result.append("--debug")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "train-smoke", "train", "evaluate"))
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="ggretinex+gsa-swin")
    parser.add_argument("--stage", choices=STAGES, default="ll")
    parser.add_argument("--epochs", type=int, default=12)
    arguments = parser.parse_args()
    adapted = Path("/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt")
    if arguments.action != "smoke" and not adapted.is_file():
        raise FileNotFoundError(f"Depth adaptation must finish before {arguments.action}: {adapted}")
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": "1", "EDPOSE_ExLPose_PATH": str(UDAPOSE / "data" / "ExLPose"), "pretrain_model_path": str(UDAPOSE / "ckpts"), "PYTHONPATH": f"{ROOT}:{UDAPOSE}"})
    stages = STAGES if arguments.action == "evaluate" else (arguments.stage,)
    for stage in stages:
        debug = arguments.action in {"smoke", "train-smoke"}
        epochs = 1 if arguments.action == "train-smoke" else arguments.epochs
        subprocess.run(command(arguments.action, arguments.variant, stage, debug, epochs), cwd=UDAPOSE, env=environment, check=True)


if __name__ == "__main__":
    main()
