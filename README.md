# Track2Gallery

[![Checks](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--only-176858)](LICENSE)

Track2Gallery turns a single video into **one folder of cropped images per inferred person**.
It uses YOLOv5 to detect people and a Swin Transformer for person re-identification (Re-ID).
Position links nearby detections, timing rules out impossible matches, and appearance
helps reconnect the same person across gaps. Gallery IDs are local to one run of one video.

## Reconnecting fragmented tracklets

When two people cross paths, a crop can contain parts of both people. Discarding those
crops protects the appearance features but can break a continuous track into shorter
sequences called **tracklets**. A person leaving the frame and returning can cause a
similar break.

![Five tracklets form two galleries. Red crosses mark discarded crops in frames 2 and 3. Arrows connect T1 to T3 to T5 and T2 to T4. Both people are visible in frame 7.](docs/assets/reconnection.svg)

**Why does T5 join gallery 0001?** Follow the person in green through the example.

1. **Position** — The tracker links detections with nearby centers. The crossing
   interrupts T1 and T2. Tracking resumes with T3 and T4 in frame 4, and the person
   in green returns as T5 in frame 7.
2. **Time** — T4 and T5 both appear in frame 7. The system rules out T4's gallery
   before comparing appearances. T3 ended in frame 4, so its gallery remains eligible.
3. **Appearance** — Re-ID compares the first crop of T5 with the last crop of each
   eligible gallery. The best cosine similarity must exceed **0.50** by default.
   In this illustration, T3 scores **0.90**, so T5 joins T1 and T3 in gallery 0001.

The illustration uses `max_frame_gap=1` and `min_tracklet_length=1` to show all three
reconnections. The [default tracker](docs/architecture.md#link-motion-then-appearance)
links detections up to three frames apart and discards single-detection tracklets.

## Filtering occluded detections with dual NMS

A high detection score tells us that a person is present. It says little about
whether the crop also contains someone else. Before tracking, Track2Gallery runs
two independent rounds of non-maximum suppression (NMS) on **one set of YOLOv5
predictions per frame**.

![Primary NMS keeps the 0.90 and 0.95 boxes. Auxiliary NMS also retains the 0.85 box, revealing an overlap. Only the isolated 0.95 crop survives.](docs/assets/dual-nms.svg)

- **Primary NMS** selects candidate crops. In the illustration, the 0.90 box
  suppresses the 0.85 box, hiding evidence of a second person.
- **Auxiliary NMS** keeps more predictions, merges near-duplicates, then checks
  how much of each box another box covers. It flags the overlapping pair.
- **Crop selection** removes primary boxes that match a flagged box by prediction
  ID or position. The isolated 0.95 crop passes unchanged.

### Watch the filter in action

Watch the person in the background during **frames 12–15**. Their box disappears
from the primary view but remains visible in the auxiliary view. The striped area
shows the overlap that causes the remaining primary crop to be rejected.

![Synchronized views of two visitors crossing paths. Primary shows candidate boxes, Auxiliary highlights overlap, and After filtering shows only the accepted crops.](docs/assets/dual-nms-demo.gif)

At frame 14, the foreground detection scores **0.916** and the background detection
scores **0.867**. Only the foreground box clears the primary threshold. The auxiliary
branch sees both boxes and measures **58.6% mean coverage**, above the **25%**
overlap threshold. The output is empty until both crops pass again at frame 16.

For this clip, we used YOLOv5x v7.0 (ONNX) and raised the primary confidence threshold
from **0.75 to 0.90** to make the difference visible. The auxiliary threshold
remained at **0.25**. The crossing is slowed down for viewing.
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

## Limitations and evaluation

### Known limitations

- **Error propagation.** Each match updates the gallery's visual reference to the
  last crop of the newly attached tracklet. If a tracklet from another person
  joins by mistake, later matches can follow that person and compound the error.
- **Appearance and endpoint quality.** Similar outfits can merge different people.
  A clothing change or a poor first or last crop can split one person across galleries.
- **Heavy occlusion.** The filter can discard useful observations or mistake two
  nearly coincident people for duplicate detections.

### Evaluation

The annotated clip demonstrates crop selection. Identity accuracy on a public
benchmark remains unmeasured.

| Measurement | Result | Scope |
| --- | --- | --- |
| Median processing time | 124.07 s on CPU vs. 27.92 s on Apple MPS | One 902-frame clip with real models, before the two-pass pipeline |
| Peak resident memory | About 564 MiB before vs. 104 MiB after the two-pass change | One synthetic 180-frame run per revision with model substitutes |

See [performance measurements](docs/benchmarks.md) for methodology and revision
details. Run the [test suite](tests/) with `uv run --locked pytest -q tests`.
Real-model checks are opt-in.

## License and credits

Track2Gallery is licensed under [AGPL-3.0-only](LICENSE). It builds on
[Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and
[Zhedong Zheng's Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license details.
