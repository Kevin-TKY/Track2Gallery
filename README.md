# Track2Gallery

Turn one video into a folder of cropped images for each estimated person. A person ID is
local to a single run. The project does not assign names or link people across videos.

**Status.** The default pipeline filters Re-ID candidates with dual NMS and
occlusion matching. Experiment runs can snapshot the resolved config and reuse
decoded YOLO predictions plus Re-ID embeddings. YOLOv5 and Re-ID can run on CPU,
MPS or CUDA independently. Local inference loads converted YOLOv5 safetensors
and the Swin Re-ID checkpoint. No model weights or visitor footage are stored
in Git.

This project is licensed under AGPL-3.0-only. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Installation

Use Python 3.12 and uv from the repository root.

```bash
uv sync --locked
```

Real model inference also needs the optional models group:

```bash
uv sync --locked --group models
```

Copy `configs/models.local.example.json` to `configs/models.local.json` and point the
relative weight paths at files under `weights/`. Verify SHA-256 values before the first
run. Do not commit `weights/`, visitor videos or `configs/models.local.json`.

## Usage

```bash
uv run --locked track2gallery --help
uv run --locked python -m track2gallery --version
uv run --locked --group models track2gallery --source sample.mp4 --output output --config configs/models.local.json
```

Device selection uses the existing JSON/YAML config. A legacy top-level
`"device": "cpu"` keeps both models on CPU. `runtime.device` is the shared
default; `detector.device` or `detection.device` and `reid.device` override it.
CLI flags `--device`, `--detector-device` and `--reid-device` take priority.
`auto` tries CUDA, then MPS, then CPU. An explicit unavailable device fails
instead of falling back.

```bash
# Keep the local CPU config unchanged
uv run --locked --group models track2gallery --source data/sample.mp4 --output outputs/cpu \
  --config configs/models.local.json --detector-device cpu --reid-device cpu

# Full MPS
uv run --locked --group models track2gallery --source data/sample.mp4 --output outputs/mps \
  --config configs/models.local.json --detector-device mps --reid-device mps --reid-batch-size 32

# Mixed: MPS detector, CPU Re-ID
uv run --locked --group models track2gallery --source data/sample.mp4 --output outputs/mixed \
  --config configs/models.local.json --detector-device mps --reid-device cpu
```

Confirm the actual forward device in `summary.json` or experiment
`metrics.json`: `detector_forward_device` and `reid_forward_device`. A cache hit
leaves those fields empty because no forward ran. Repeat the four-combination
benchmark with cache disabled:

```bash
uv run --locked --group models python scripts/benchmark_devices.py \
  --source outputs/segment-900.mp4 --config configs/models.local.json \
  --output-root outputs/task06-bench --rounds 3 --warmup 3 --reid-batch-size 32
```

The output directory must be missing or empty. Each kept crop is written as
`output/0001/frame_00000012.jpg`. Metadata lives under `output/metadata/`:

- `detections.csv` — every Primary candidate, rejection reason, identity and relative image path
- `tracklets.json` — short-term track membership
- `identities.json` — identity membership and greedy linking decisions
- `summary.json` — counts, threshold and local weight filenames

A valid video with no accepted people still writes empty metadata and exits 0.

## Experiments and cache

The original single-video command remains available. Experiment commands write a
new `outputs/<run_id>/` directory and never overwrite an earlier run. Snapshots
are stored as `config.json` because this project loads JSON and YAML.

```bash
uv run --locked --group models track2gallery cache --source data/sample.mp4 --config configs/models.local.json
uv run --locked --group models track2gallery run --source data/sample.mp4 --config configs/models.local.json \
  --experiment configs/experiments/exp01_baseline.yaml --cache-mode auto
uv run --locked --group models track2gallery benchmark --source data/sample.mp4 --config configs/models.local.json \
  --configs configs/experiments --cache-mode auto
uv run --locked --group models track2gallery run --source data/sample.mp4 \
  --config outputs/<run_id>/config.json --cache-mode readonly
```

Replace `<run_id>` with the directory printed by `run` or listed in
`outputs/benchmarks/<batch_id>/summary.csv`. `cache` only fills the YOLO layer.
The first full run still needs `--cache-mode auto` to compute missing Re-ID
embeddings. `--cache-dir` defaults to `cache/`.

| Mode | Behavior |
| --- | --- |
| `auto` | Reuse compatible entries and compute missing results. |
| `readonly` | Fail on a missing or invalid entry without running inference. |
| `off` | Bypass both inference caches for a reference run. |

`exp01_baseline` inherits the shared settings. `exp02_no_merge` disables
duplicate merging. `exp03_overlap_035` sets the auxiliary overlap threshold to
0.35. Each experiment starts from a fresh copy of the shared config.

Each run writes `config.json`, `metadata.json`, `metrics.json` and `gallery/`.
Changing NMS or overlap rules reuses pre-NMS predictions and may require new
Re-ID features. Changing detector weights, video content or input size creates a
new YOLO cache key. Counts and timings describe pipeline differences only; they
do not measure identity accuracy.

## Behavior

The default detector path runs YOLOv5 once per frame, then applies two independent
NMS branches. Primary boxes with score strictly above 0.75 can enter tracking and
Re-ID after height, border and occlusion checks. Auxiliary boxes with score
strictly above 0.25 are used only to merge duplicates and build an occlusion list.
A Primary box is rejected as `too_small`, `border` or `overlap`. Surviving Primary
boxes keep their original coordinates and go to centroid tracking. Re-ID and
greedy association are unchanged.

Set `detection.mode` to `legacy` to keep the Task 01 quality, duplicate and
overlap filters. Missing `detection` fields receive the dual-NMS defaults. The
older single-threshold `detector.confidence_threshold` and
`detector.nms_iou_threshold` apply only in legacy mode.

Association reconnects a tracklet to an earlier identity when the time
intervals do not overlap and the appearance score is strictly above the configured
threshold. Scores are cosine similarities of L2-normalized Re-ID vectors; higher is
more similar.

Identity IDs are local to one video. Frame indices are zero-based source frames.
Timestamps are milliseconds from the first decoded frame.

## Development

```bash
uv run --locked pytest -q tests
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
```

Real-model checks are opt-in and stay out of default CI:

```bash
TRACK2GALLERY_REAL_MODELS=1 uv run --locked --group models pytest -q tests/integration/test_real_models.py tests/integration/test_mps.py
```

## Limitations

- Production detection loads `weights/detector/yolov5x.safetensors`. The original
  pickled `yolov5x.pt` is kept locally and is refused by the runtime loader.
- The Swin Re-ID checkpoint loads as a tensor state dict and can run on CPU.
- A local smoke test on an authorized video completed, but no legacy reference
  gallery was available for decision-level parity.
- Venue-specific legacy masks, 5 FPS assumptions and the 499-image cap are not used.
- Raising the Auxiliary NMS IoU threshold can leave duplicate boxes in the
  occlusion branch. Two real people with heavy overlap can also be merged into
  one Auxiliary representative.
- Inference caches and experiment outputs stay local under `cache/` and
  `outputs/`. A cache hit can still decode the video to rebuild Re-ID crops.
- YOLO and Re-ID caches include the resolved device. Older caches without that
  identifier are treated as incompatible.
- On the measured 180-second clip, CPU YOLO dominated runtime. Re-ID MPS helped
  the isolated encoder more than the end-to-end gallery, because only a few
  endpoint crops were encoded.

## Model provenance

The person detector is the official Ultralytics YOLOv5 v7.0 `yolov5x.pt`
checkpoint. Acquisition is user-confirmed. The standard upstream model uses
COCO. The current upstream license is AGPL-3.0; the v7.0 release shipped under
GPL-3.0.

The Re-ID weights are user-confirmed, self-trained using
[Layumi's Person Re-ID framework](https://github.com/layumi/Person_reID_baseline_pytorch).
The upstream framework is MIT-licensed. Recovered `opts.yaml` records a
Market-style training directory, 751 classes, DG-Market, Swin, Circle loss and
60 epochs.

See [docs/legacy_import_report.md](docs/legacy_import_report.md) for hashes,
conversion, recovered training parameters and preprocessing. Local use of the
weights is authorized. Public redistribution remains pending verification
before public release.

## Development plan

| Task | Deliverable |
| --- | --- |
| [01](docs/spec/task01.md) | Inspect the legacy pipeline, import local assets, filter detections and build tracklets. |
| [02](docs/spec/task02.md) | Group fragmented tracklets into identities using time constraints and appearance scores. |
| [03](docs/spec/task03.md) | Connect video decoding, YOLOv5, Re-ID inference and gallery export in one CLI. |
| [04](docs/spec/task04.md) | Filter Re-ID candidates with dual NMS and occlusion matching. |
| [05](docs/spec/task05.md) | Snapshot experiment configs and reuse detector and Re-ID inference. |
| [06](docs/spec/task06.md) | Run YOLOv5 and Re-ID on independent CPU, MPS or CUDA devices. |

See the [roadmap](docs/roadmap.md) for acceptance criteria and [AGENTS.md](AGENTS.md)
for contribution instructions. Start with [the local handoff](START_HERE.md).
