# Track2Gallery

Turn one video into a folder of cropped images for each estimated person. A person ID is
local to a single run. The project does not assign names or link people across videos.

The pipeline filters Re-ID candidates with dual NMS and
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
uv run --locked --group models track2gallery run --source sample.mp4 --output-root output --config configs/models.local.json
```

Use an up-to-date local config. If upgrading from a previous version,
keep your model paths and checksums, remove the single-branch
`detector.confidence_threshold`, `detector.nms_iou_threshold` and
`reid.legacy_threshold` fields, and set `association.threshold` to `0.5`.
Use `detection.primary` and `detection.auxiliary` for the two NMS branches.
Use `detector.device` for the detector. Only `max_distance`, `max_frame_gap` and `min_tracklet_length` belong under
`tracking`. Old snapshots containing removed fields must be migrated in a
separate copy before use.

`runtime.device` sets the shared default. `detector.device` and `reid.device` override it.
CLI flags `--device`, `--detector-device` and `--reid-device` take priority.
`auto` tries CUDA, then MPS, then CPU. An explicit unavailable device fails
instead of falling back.

```bash
# Keep the local CPU config unchanged
uv run --locked --group models track2gallery run --source data/sample.mp4 --output-root outputs/cpu \
  --config configs/models.local.json --detector-device cpu --reid-device cpu

# Full MPS
uv run --locked --group models track2gallery run --source data/sample.mp4 --output-root outputs/mps \
  --config configs/models.local.json --detector-device mps --reid-device mps --reid-batch-size 32

# Mixed: MPS detector, CPU Re-ID
uv run --locked --group models track2gallery run --source data/sample.mp4 --output-root outputs/mixed \
  --config configs/models.local.json --detector-device mps --reid-device cpu
```

Check `detector_forward_device` and `reid_forward_device` in the run's
`metrics.json` to confirm where inference ran. A cache hit
leaves those fields empty because no forward ran. Repeat the four-combination
benchmark with cache disabled:

```bash
uv run --locked --group models python scripts/benchmark_devices.py \
  --source outputs/segment-900.mp4 --config configs/models.local.json \
  --output-root outputs/task06-bench --rounds 3 --warmup 3 --reid-batch-size 32
```

The `run` command prints a fresh run directory under `--output-root` (default
`outputs/`). Each kept crop is written as `gallery/0001/frame_00000012.jpg`
within that directory. Metadata lives under `gallery/metadata/`.

- `detections.csv` — every Primary candidate, rejection reason, identity and relative image path
- `tracklets.json` — short-term track membership
- `identities.json` — identity membership and greedy linking decisions
- `summary.json` — counts, threshold and local weight filenames

A valid video with no accepted people still writes empty metadata and exits 0.

## Experiments and cache

Each run stores its effective settings in `config.json`. Replay checks the
video and both model hashes when recorded. Use the same model assets and
source video for a replay.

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

All three presets set `association.threshold` to `0.5`. `exp01_baseline` keeps the other shared settings. `exp02_no_merge` disables
duplicate merging. `exp03_overlap_035` sets the auxiliary overlap threshold to
0.35. Each experiment starts from a fresh copy of the shared config.

Each run writes `config.json`, `metadata.json`, `metrics.json` and `gallery/`.
Changing NMS or overlap rules reuses pre-NMS predictions and may require new
Re-ID features. Changing detector weights, video content or input size creates a
new YOLO cache key. Counts and timings describe pipeline differences only; they
do not measure identity accuracy.

## Behavior

The detector runs YOLOv5 once per uncached frame, then applies two independent NMS branches. Primary boxes with score strictly above 0.75 can enter tracking and
Re-ID after height, border and occlusion checks. Auxiliary boxes with score
strictly above 0.25 are used only to merge duplicates and build an occlusion list.
A Primary box is rejected as `too_small`, `border` or `overlap`. Surviving Primary
boxes keep their original coordinates and go to centroid tracking.

Association compares L2-normalized appearance vectors from the previous
identity's last crop and the new tracklet's first crop. It requires a strictly
earlier end frame and cosine similarity **greater than** `association.threshold`
(default `0.5`). A score equal to the threshold starts a new identity.

For videos with surviving tracklets, the pipeline decodes the source twice.
The first pass records detections and timestamps. The second writes temporary
JPEGs inside the gallery and feeds original pixels to Re-ID in bounded batches.
It does not rerun detection. Once identities are known the JPEGs move into
their final folders without re-encoding. Keep the input unchanged while running.
Metadata and embeddings still scale with the number of detections and endpoints.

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

## Contributing

See the [roadmap](docs/roadmap.md) for validation results and
[AGENTS.md](AGENTS.md) for contribution instructions.
