"""Collect official full-evaluation AP without mixing it with proxy metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = Path("/mnt/lexar4tb/depth_udapose/runs")
RESULTS = ROOT / "research" / "depth_udapose" / "results"
STAGES = ("wl", "ll", "lln", "llh", "lle", "a7m3", "ricoh3")


def final_record(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No evaluation records in {path}")
    return records[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="ggretinex+gsa-swin")
    parser.add_argument("--record", action="store_true")
    arguments = parser.parse_args()
    run_root = ARTIFACTS / arguments.variant
    metrics: dict[str, float] = {}
    for stage in STAGES:
        log = run_root / stage / "log.txt"
        if not log.is_file():
            raise FileNotFoundError(log)
        record = final_record(log)
        metrics[stage] = 100.0 * float(record["test_coco_eval_keypoints_detr"][0])
    metrics["ocn_average"] = (metrics["a7m3"] + metrics["ricoh3"]) / 2.0
    checkpoint_root = run_root / "train"
    best = checkpoint_root / "checkpoint_best_regular.pth"
    latest = checkpoint_root / "checkpoint.pth"
    output = {
        "experiment": f"+{arguments.variant}",
        "evaluation_mode": "official_full",
        "source_regime": "ExLPose-source",
        "checkpoint": str(best if best.is_file() else latest),
        "metrics_percent": metrics,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    destination = RESULTS / f"official_metrics_{arguments.variant.replace('+', '_')}.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    if arguments.record:
        ledger = RESULTS / "experiments.jsonl"
        existing = ledger.read_text() if ledger.is_file() else ""
        serialized = json.dumps(output, sort_keys=True)
        if serialized not in existing:
            with ledger.open("a") as stream:
                stream.write(serialized + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
