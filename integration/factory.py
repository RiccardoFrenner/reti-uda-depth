"""Factory used by the minimal UDAPose integration hook."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import torch

from ..depth.midas import MidasDepthModel
from ..fusion.retinex import DepthGuidedRetinexFormer
from .model import DepthInputAdapter

LOGGER = logging.getLogger(__name__)


def _load_retinex(
    source_root: Path,
    checkpoint: Path,
    adapted_checkpoint: Path | None = None,
    reliability_gated: bool = False,
):
    architecture = source_root / "basicsr" / "models" / "archs" / "RetinexFormer_arch.py"
    spec = importlib.util.spec_from_file_location("depth_udapose_retinexformer", architecture)
    if spec is None or spec.loader is None:
        raise ImportError(architecture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    baseline = module.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    baseline.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
    enhancer = DepthGuidedRetinexFormer(
        baseline, (128, 256, 512), n_feat=40, reliability_gated=reliability_gated
    )
    if adapted_checkpoint is not None and adapted_checkpoint.is_file():
        adapted = torch.load(adapted_checkpoint, map_location="cpu", weights_only=False)
        enhancer.load_state_dict(adapted["model"] if "model" in adapted else adapted, strict=True)
        LOGGER.info("Loaded adapted Retinex fusion from %s", adapted_checkpoint)
    return enhancer


def attach_depth_input_adapter(model, args):
    """Attach the configured student and optional GG-style Retinex consumer."""
    hub = Path(args.depth_midas_hub)
    initial = Path(args.depth_student_initial_checkpoint)
    adapted = Path(args.depth_student_checkpoint)
    student = MidasDepthModel.load(hub, initial, args.depth_student_name)
    if adapted.is_file():
        state = torch.load(adapted, map_location="cpu", weights_only=False)
        student.load_state_dict(state["model"] if "model" in state else state, strict=True)
        checkpoint = adapted
    else:
        LOGGER.warning("Adapted student is absent; using initialization for plumbing only: %s", initial)
        checkpoint = initial
    enhancer = None
    if getattr(args, "depth_retinex_enabled", False):
        adapted_retinex = getattr(args, "depth_retinex_checkpoint", None)
        enhancer = _load_retinex(
            Path(args.retinex_source_root),
            Path(args.retinex_checkpoint),
            Path(adapted_retinex) if adapted_retinex else None,
            reliability_gated=getattr(args, "depth_reliability_gated", False),
        )
    geometry_enabled = getattr(args, "depth_geometry_enabled", True)
    model.depth_input_adapter = DepthInputAdapter(
        student,
        enhancer,
        freeze_depth=getattr(args, "freeze_depth", True),
        geometry_enabled=geometry_enabled,
        geometry_reliability_enabled=getattr(args, "depth_geometry_reliability_enabled", False),
    )
    LOGGER.info("Attached depth student=%s checkpoint=%s retinex=%s geometry=%s", args.depth_student_name, checkpoint, enhancer is not None, geometry_enabled)
    return model
