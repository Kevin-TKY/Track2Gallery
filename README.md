# Track2Gallery

Turn one video into a folder of cropped images for each estimated person. A person ID is
local to a single run. The project does not assign names or link people across videos.

**Status.** Synthetic gallery export is implemented. Local inference loads converted
YOLOv5 safetensors and the Swin Re-ID checkpoint. No model weights or visitor footage
are stored in Git.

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

The output directory must be missing or empty. Each kept crop is written as
`output/0001/frame_00000012.jpg`. Metadata lives under `output/metadata/`:

- `detections.csv` — every raw box, rejection reason, identity and relative image path
- `tracklets.json` — short-term track membership
- `identities.json` — identity membership and greedy linking decisions
- `summary.json` — counts, threshold and local weight filenames

A valid video with no accepted people still writes empty metadata and exits 0.

## Behavior

A detector supplies person boxes. Quality filters and centroid tracking produce
tracklets. Association reconnects a tracklet to an earlier identity when the time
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
TRACK2GALLERY_REAL_MODELS=1 uv run --locked --group models pytest -q tests/integration/test_real_models.py
```

## Limitations

- Production detection loads `weights/detector/yolov5x.safetensors`. The original
  pickled `yolov5x.pt` is kept locally and is refused by the runtime loader.
- The Swin Re-ID checkpoint loads as a tensor state dict and can run on CPU.
- A local smoke test on an authorized video completed, but no legacy reference
  gallery was available for decision-level parity.
- Venue-specific legacy masks, 5 FPS assumptions and the 499-image cap are not used.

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

See the [roadmap](docs/roadmap.md) for acceptance criteria and [AGENTS.md](AGENTS.md)
for contribution instructions. Start with [the local handoff](START_HERE.md).
