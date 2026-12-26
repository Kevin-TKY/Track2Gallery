"""Benchmark CPU and MPS device combinations with the production pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from track2gallery.device import runtime_report, synchronize
from track2gallery.pipeline import GalleryBuilder, _load_detector, _load_encoder
from track2gallery.settings import apply_cli_devices, load_pipeline_config

COMBINATIONS = (
    ("A", "cpu", "cpu"),
    ("B", "mps", "cpu"),
    ("C", "cpu", "mps"),
    ("D", "mps", "mps"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/task06"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reid-batch-size", type=int, default=32)
    args = parser.parse_args()

    root = Path.cwd()
    base = load_pipeline_config(args.config, root=root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    report = {
        "runtime": runtime_report(),
        "source": str(args.source),
        "cache_mode": "off",
        "precision": "float32",
        "reid_batch_size": args.reid_batch_size,
        "rounds": [],
        "summary": [],
    }

    for round_index in range(args.rounds):
        order = COMBINATIONS[round_index % 4 :] + COMBINATIONS[: round_index % 4]
        for name, detector_device, reid_device in order:
            config = apply_cli_devices(
                base,
                detector_cli=detector_device,
                reid_cli=reid_device,
                reid_batch_size=args.reid_batch_size,
            )
            detector = _load_detector(config)
            encoder = _load_encoder(config)
            _warmup(detector, encoder, args.warmup)
            output = args.output_root / f"{name}_r{round_index + 1}"
            synchronize(config.detector_device)
            synchronize(config.reid_device)
            started = time.perf_counter()
            builder = GalleryBuilder(
                config, detector=detector, encoder=encoder, cache_mode="off"
            )
            builder.run(args.source, output)
            synchronize(config.detector_device)
            synchronize(config.reid_device)
            elapsed = time.perf_counter() - started
            stats = builder.last_stats
            row = {
                "combo": name,
                "round": round_index + 1,
                "detector_device": config.detector_device,
                "reid_device": config.reid_device,
                "detector_forward_device": stats.extra.get("detector_forward_device"),
                "reid_forward_device": stats.extra.get("reid_forward_device"),
                "frames": stats.frames_processed,
                "yolo_forwards": stats.yolo_forward_calls,
                "reid_images": stats.reid_computed,
                "elapsed_seconds": elapsed,
                "fps": stats.frames_processed / elapsed if elapsed else None,
                "reid_images_per_second": (
                    stats.reid_computed / elapsed if elapsed and stats.reid_computed else None
                ),
                "images": stats.extra.get("images"),
                "identities": stats.extra.get("identities"),
                "output": str(output),
            }
            report["rounds"].append(row)
            print(json.dumps(row))

    for name, detector_device, reid_device in COMBINATIONS:
        values = [row["elapsed_seconds"] for row in report["rounds"] if row["combo"] == name]
        report["summary"].append(
            {
                "combo": name,
                "detector_device": detector_device,
                "reid_device": reid_device,
                "median_seconds": statistics.median(values),
                "min_seconds": min(values),
                "max_seconds": max(values),
            }
        )
    baseline = next(
        item["median_seconds"] for item in report["summary"] if item["combo"] == "A"
    )
    for item in report["summary"]:
        item["speedup_vs_a"] = baseline / item["median_seconds"]

    (args.output_root / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_root / "benchmark.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rounds"][0]))
        writer.writeheader()
        writer.writerows(report["rounds"])
    print(json.dumps(report["summary"], indent=2))
    return 0


def _warmup(detector: object, encoder: object, count: int) -> None:
    import numpy as np

    from track2gallery.structures import BoundingBox, Detection

    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    detection = Detection(1, 0, BoundingBox(40, 40, 120, 240), 0.9)
    infer = detector.infer_decoded
    encode = encoder.encode
    for _ in range(count):
        infer(frame, 0)
        encode(frame, detection)
    device = str(getattr(detector, "device", "cpu"))
    synchronize("mps" if "mps" in device else "cpu")


if __name__ == "__main__":
    raise SystemExit(main())
