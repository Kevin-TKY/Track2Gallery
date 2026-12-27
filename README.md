# Track2Gallery

[![Checks](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--only-176858)](LICENSE)

Track2Gallery turns a single video into **one folder of cropped images per inferred person**.
It filters out crowded crops and reconnects short tracks when someone disappears and
returns. Each ID belongs to one run of one video.

![Two people overlap at frame 2. Following a gap, tracklet T4 rejoins T1 in gallery 0001. T2 stays in gallery 0002.](docs/assets/reconnection.svg)

In this [synthetic example](tests/integration/test_pipeline.py), the tracker can bridge
the short gap from frame 1 to 4. The next sighting at frame 8 starts a new tracklet,
**T4**. It scores **0.90** against T1 and **0.10** against T2. Only the first score
exceeds the default cosine similarity threshold of **0.5**, so T4 joins gallery 0001.
T1 and T2 appear at the same time and cannot share an ID.

## Try it without model weights

From a checkout with [uv](https://docs.astral.sh/uv/) and Python 3.12, run the
[demo](scripts/demo.py) from the repository root.

```bash
uv sync --locked
uv run --locked python -m scripts.demo
```

The demo generates a ten-frame video of colored rectangles. It uses fixed detections
and embeddings to exercise the actual filtering, tracking, association and export code.
The illustrations above represent the decisions. The demo does not measure model accuracy.

```text
gallery/0001/  5 crops from frames [0, 1, 4, 8, 9]
gallery/0002/  3 crops from frames [0, 1, 4]
```

Open the printed `outputs/demo-…/` directory to inspect the video and JPEGs. In
`gallery/metadata/`, use `detections.csv` to trace each crop to a frame, timestamp
and bounding box. Open `identities.json` to see which tracklets joined and why.

## Why filter twice?

A detector can be confident that a crop contains a person even when someone else
is also in the crop. Track2Gallery applies two sets of non-maximum suppression
(NMS) settings to **one set of YOLOv5 predictions** per frame.

![Primary NMS selects two crops. The auxiliary branch merges duplicates and finds an overlapping person. Only the clear crop passes.](docs/assets/dual-nms.svg)

In this [separate test case](tests/integration/test_dual_nms_pipeline.py), the primary
branch selects boxes 1 and 4. The auxiliary branch merges duplicate boxes 1 and 2,
then finds that box 3 covers **35%** of the merged box. That exceeds the **25%**
coverage threshold. Box 1 is rejected before tracking, and box 4 survives.
The 0.35 detection confidence and 35% spatial coverage measure different things.

## Run on your own video

Follow the [model setup guide](docs/models.md) to configure a compatible YOLOv5x
detector and Swin Re-ID encoder. Weights and visitor footage are excluded from the
repository. Use footage you have permission to process.

```bash
uv run --locked --group models track2gallery run \
  --source data/sample.mp4 --config configs/models.local.json \
  --output-root outputs
```

Each run saves the gallery, resolved configuration and metrics in its own directory.
YOLOv5 and Re-ID can use CPU, Apple MPS or CUDA independently. The
[experiment guide](docs/experiments.md) shows how to compare filters using cached
predictions.

## Limits and evaluation

The appearance encoder compares the last crop of a prior tracklet with the first
crop of a new one. Similar outfits can cause false matches. A change of clothing
can split one person across galleries. Heavy occlusion can remove useful crops.

- [Pipeline design](docs/architecture.md) explains the time constraint, overlap rules and endpoint matching.
- [Performance measurements](docs/benchmarks.md) report device timings and peak memory for specific revisions. Identity accuracy on a public benchmark remains unmeasured.
- [Tests](tests/) run with `uv run --locked pytest -q tests`. Real-model checks are opt-in.

## License and credits

Track2Gallery is licensed under [AGPL-3.0-only](LICENSE). It builds on
[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and
[Zhedong Zheng's Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license details.
