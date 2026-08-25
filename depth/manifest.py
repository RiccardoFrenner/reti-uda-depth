"""Build deduplicated well-lit-to-low-light pseudo-depth manifests."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DepthPair:
    sample_id: str
    well_lit: str
    low_light: str
    depth: str
    regime: str


def build_paired_exlpose_manifest(dataset_root: Path, cache_root: Path, output: Path) -> list[DepthPair]:
    annotations = dataset_root / "Annotations" / "Annotations" / "ExLPose"
    well_lit = json.loads((annotations / "ExLPose_train_WL.json").read_text())["images"]
    low_light = json.loads((annotations / "ExLPose_train_LL.json").read_text())["images"]
    low_by_id = {int(item["id"]): item for item in low_light}
    if len(low_by_id) != len(low_light):
        raise ValueError("Duplicate image IDs in ExLPose_train_LL.json")
    pairs = []
    for source in well_lit:
        image_id = int(source["id"])
        target = low_by_id.get(image_id)
        if target is None:
            raise ValueError(f"No low-light pair for well-lit image ID {image_id}")
        pairs.append(DepthPair(str(image_id), source["file_name"], target["file_name"], str(cache_root / f"{image_id:06d}.npz"), "paired_real_proxy"))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text("\n".join(json.dumps(asdict(pair), sort_keys=True) for pair in pairs) + "\n")
    temporary.replace(output)
    return pairs


def read_manifest(path: Path) -> list[DepthPair]:
    return [DepthPair(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def build_official_synthetic_manifest(synthetic_root: Path, paired_manifest: Path, output: Path) -> list[DepthPair]:
    """Map every released synthetic variant to its single source-depth cache."""
    source_pairs = {pair.sample_id: pair for pair in read_manifest(paired_manifest)}
    pairs = []
    for directory in sorted(synthetic_root.iterdir(), key=lambda path: int(path.name)):
        if not directory.is_dir():
            continue
        source = source_pairs.get(directory.name)
        if source is None:
            raise ValueError(f"Synthetic source ID {directory.name} has no well-lit/depth record")
        variants = sorted(directory.glob("stylized_*.webp"))
        if len(variants) != 10:
            raise ValueError(f"Expected 10 variants for source {directory.name}, found {len(variants)}")
        for variant in variants:
            pairs.append(DepthPair(f"{directory.name}/{variant.stem}", source.well_lit, str(Path(directory.name) / variant.name), source.depth, "official_synthetic"))
    if len(pairs) != 20650:
        raise ValueError(f"Expected 20,650 official synthetic samples, found {len(pairs)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text("\n".join(json.dumps(asdict(pair), sort_keys=True) for pair in pairs) + "\n")
    temporary.replace(output)
    return pairs
