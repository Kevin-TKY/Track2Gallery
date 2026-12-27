"""Run a synthetic example from the repository root without downloading models."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

from tests.helpers import FixtureDetector, TableEncoder, painted_frames, write_video
from track2gallery.pipeline import GalleryBuilder
from track2gallery.settings import pipeline_config_from_payload


def main() -> None:
    """Export inspectable, synthetic input, crops and metadata in a fresh directory."""
    root = Path("outputs")
    root.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="demo-", dir=root))
    video = run / "synthetic.mp4"
    write_video(video, painted_frames())
    config = pipeline_config_from_payload(
        {
            "device": "cpu",
            "camera_id": "synthetic",
            "detector": {"weights_path": "unused.pt", "config_path": "unused.yaml"},
            "reid": {"weights_path": "unused.pth", "config_path": "unused.yaml"},
        },
        root=run,
    )
    builder = GalleryBuilder(config, detector=FixtureDetector(), encoder=TableEncoder())
    gallery = builder.run(video, run / "gallery")
    print(f"Synthetic demo with fixed predictions and embeddings in {run}")
    frames: dict[str, list[int]] = defaultdict(list)
    with (gallery / "metadata" / "detections.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["identity_id"]:
                frames[row["identity_id"]].append(int(row["frame_index"]))
    for identity, indices in sorted(frames.items()):
        print(f"gallery/{identity}/  {len(indices)} crops from frames {sorted(indices)}")


if __name__ == "__main__":
    main()
