# Track2Gallery

**English** | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

[![Checks](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--only-176858)](LICENSE)

Track2Gallery turns a single video into **one folder of cropped images per inferred person**.
A person who leaves the frame and returns can still appear in the same gallery.
Each gallery ID is local to one run of one video.

YOLOv5 detects people in each frame. The tracker uses **position** to group
nearby detections into short tracks. To reconnect those tracks, Track2Gallery
first rules out matches that overlap in **time**. A Swin Transformer trained
for person re-identification (Re-ID) then provides the **appearance** features
used to compare the remaining candidates.

## Reconnecting fragmented tracklets

### Tracklet construction

A **tracklet** is a short sequence of detections linked by proximity. The tracker
compares bounding box centers across nearby frames and extends each tracklet
with the closest available detection within the distance limit.

In the example below, the tracker follows two people as T1 and T2.
When they cross paths, the filter discards both crops in
frames 2 and 3 because each crop contains parts of both people. Tracking resumes
in frame 4 with two new tracklets, T3 and T4. The person in green leaves the
frame and returns in frame 7, starting T5.

![Five tracklets form two galleries. Red crosses mark discarded crops in frames 2 and 3. Arrows connect T1 to T3 to T5 and T2 to T4. Both people are visible in frame 7.](docs/assets/reconnection.svg)

*To make each break visible, this illustration uses `max_frame_gap=1` and
`min_tracklet_length=1`. The [default tracker](docs/architecture.md#link-motion-then-appearance)
can link detections up to three frames apart and requires at least two detections per tracklet.*

### Tracklet association

Once tracklets are built, **their positions no longer affect the match**.
A person can exit on one side of the frame and return on the other.

**Why does T5 join gallery 0001?**

1. **Temporal exclusion.** T4 and T5 are both visible in frame 7, so the system
   skips gallery 0002 without comparing appearances. Gallery 0001 remains eligible
   because its latest tracklet, T3, ended in frame 4.
2. **Appearance matching.** Re-ID compares the first crop of T5 with the last
   crop of T3. In this example, their cosine similarity is **0.90**, above the
   default threshold of **0.50**. T5 joins T1 and T3 in gallery 0001.

For each new tracklet, the system compares its first crop with the last crop of
every eligible gallery. It selects the highest score above the threshold. If no
gallery qualifies, the new tracklet starts its own gallery.

## Filtering occluded detections with dual NMS

A detector can be confident that a person is present even when the crop includes
someone else. To keep those mixed crops out of Re-ID, Track2Gallery applies two
sets of non-maximum suppression (NMS) settings to **one set of YOLOv5 predictions
per frame** before tracking.

![Primary NMS keeps the 0.90 and 0.95 boxes. Auxiliary NMS also retains the 0.85 box, revealing an overlap. Only the isolated 0.95 crop survives.](docs/assets/dual-nms.svg)

- **Primary NMS** selects candidate crops. In the illustration, the 0.90 box
  suppresses the 0.85 box, hiding evidence of a second person.
- **Auxiliary NMS** keeps more predictions, merges near-duplicates, then checks
  how much of each box another box covers. It flags the overlapping pair.
- **Crop selection** removes primary boxes that match a flagged box by prediction
  ID or position. The isolated 0.95 crop passes unchanged.

### Watch the filter in action

Follow the person in the background during **frames 12–15**. Their box disappears
from the primary view but remains visible in the auxiliary view. The striped area
marks the overlap. The right panel shows only crops that pass the filter.

![Synchronized views of two visitors crossing paths. Primary shows candidate boxes, Auxiliary highlights overlap, and After filtering shows only the accepted crops.](docs/assets/dual-nms-demo.gif)

For this clip, we raised the primary confidence threshold from **0.75 to 0.90**
and kept the auxiliary threshold at **0.25**. At frame 14, only the foreground
detection (**0.916**) clears the primary threshold. The auxiliary branch also
detects the person behind them (**0.867**). The boxes have **58.6% mean coverage**,
above the **25%** overlap threshold, so the foreground crop is rejected.
Both crops pass again at frame 16.

The demo uses YOLOv5x v7.0 (ONNX). Playback slows during the crossing.
See [filtering rules](docs/architecture.md#filter-crops-before-tracking) for the
default NMS settings, duplicate merging and overlap tests.

## Try it without model weights

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to
run a separate [synthetic example](scripts/demo.py) with fixed detections and embeddings.

```bash
uv sync --locked
uv run --locked python -m scripts.demo
```

Open the printed output directory to inspect the generated video of colored
rectangles and the two galleries.

```text
gallery/0001/  5 crops from frames [0, 1, 4, 8, 9]
gallery/0002/  3 crops from frames [0, 1, 4]
```

## Run on your own video

Install the model dependencies and create a local configuration if you do not already have one.

```bash
uv sync --locked --group models
cp -n configs/models.local.example.json configs/models.local.json
```

Follow the [model setup guide](docs/models.md) to point the local configuration
at compatible YOLOv5x and Swin Re-ID weights and verify their hashes. Weights are
not bundled. Use a video you have permission to process.

```bash
uv run --locked --group models track2gallery run \
  --source data/sample.mp4 --config configs/models.local.json \
  --output-root outputs
```

Each run writes its resolved configuration, metrics and gallery to
`outputs/<run_id>/`. Look in `gallery/0001/`, `gallery/0002/` and subsequent
folders for the JPEGs. Under `gallery/metadata/`, use `detections.csv` to trace
a crop to its frame, timestamp and bounding box. Open `identities.json` to see
which tracklets joined and why.

YOLOv5 and Re-ID can run independently on CPU, Apple MPS or CUDA. The
[experiment guide](docs/experiments.md) shows how to compare filtering settings
without repeating detector inference.

## Limitations

- **Error propagation.** After a match, the last crop of the newly added tracklet
  becomes the gallery's reference. If the wrong person joins a gallery, future
  comparisons use that person's appearance and can reinforce the mistake.
- **Similar outfits and clothing changes.** People wearing similar clothes can
  end up in the same gallery. A change of clothes can split one person across galleries.
- **Endpoint quality.** A poor first or last crop can spoil a match even when
  the rest of the tracklet contains clear images.
- **Heavy occlusion.** The filter can discard useful crops or mistake two people
  who overlap almost completely for duplicate detections.

## License and credits

Track2Gallery is licensed under [AGPL-3.0-only](LICENSE). It builds on
[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and
[Zhedong Zheng's Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license details.
