"""Build the explicit paired-real depth proxy manifest."""

from pathlib import Path

from research.depth_udapose.depth.manifest import build_official_synthetic_manifest, build_paired_exlpose_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = PROJECT_ROOT / "data" / "exlpose"
OUTPUT = PROJECT_ROOT / "research" / "depth_udapose" / "manifests" / "paired_real_proxy.jsonl"
CACHE_ROOT = Path("/mnt/lexar4tb/depth_udapose/pseudo_depth/paired_real_proxy")


if __name__ == "__main__":
    pairs = build_paired_exlpose_manifest(DATASET_ROOT, CACHE_ROOT, OUTPUT)
    print(f"Wrote {len(pairs)} aligned pairs to {OUTPUT}")
    synthetic_output = OUTPUT.with_name("official_synthetic.jsonl")
    synthetic_root = Path("/mnt/lexar4tb/depth_udapose/udapose_synthetic/extracted/images")
    if synthetic_root.is_dir():
        synthetic = build_official_synthetic_manifest(synthetic_root, OUTPUT, synthetic_output)
        print(f"Wrote {len(synthetic)} official synthetic variants to {synthetic_output}")
