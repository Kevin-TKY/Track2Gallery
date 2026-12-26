# Track2Gallery

Turn one video into a folder of cropped images for each estimated person. A person ID is
local to a single run. The project does not assign names or link people across videos.

**Status — development scaffold.** The package installs and the CLI supports help and
version inspection. Video processing is planned. No model weights or visitor footage
are included.

## Development

Use Python 3.12 and uv from the repository root.

```bash
uv sync --locked
uv run --locked track2gallery --help
uv run --locked python -m track2gallery --version
uv run --locked pytest -q tests
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
```

## Planned behavior

A detector supplies person boxes. Quality filters and short-term tracking produce
tracklets. The association step can reconnect a tracklet to an earlier identity using
appearance similarity, provided the two time intervals do not overlap.

For example, if a visitor disappears and returns, both accepted crops could be written
to `output/0001/frame_00000012.jpg` and `output/0001/frame_00000097.jpg`. A second
visitor receives a different folder. Retain frame indices and linking decisions in metadata
so an incorrect match can be traced back to its source.

## Development plan

| Task | Deliverable |
| --- | --- |
| [01](docs/spec/task01.md) | Inspect the legacy pipeline, import local assets, filter detections and build tracklets. |
| [02](docs/spec/task02.md) | Group fragmented tracklets into identities using time constraints and appearance scores. |
| [03](docs/spec/task03.md) | Connect video decoding, YOLOv5, Re-ID inference and gallery export in one CLI. |

See the [roadmap](docs/roadmap.md) for acceptance criteria and [AGENTS.md](AGENTS.md)
for contribution instructions. Start with [the local handoff](START_HERE.md).

## Model provenance

The intended first integrations are [YOLOv5](https://github.com/ultralytics/yolov5)
and [Layumi's Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch).
Before distributing any model or third-party source, document the exact revision, terms,
training provenance, preprocessing and checksum. Keep private footage and weights local.
The distribution license for this new repository is pending review.
