# Model setup

The [synthetic example](../README.md#try-it-without-model-weights) runs without
external assets. For real video, supply two compatible checkpoints and their
model definitions. Track2Gallery does not download weights automatically.

## Configure a local run

1. Install the model dependencies with `uv sync --locked --group models`.
2. Copy either the [CPU example](../configs/models.local.example.json) or the
   [MPS example](../configs/models.mps.example.json) to `configs/models.local.json`.
3. Set the paths, file sizes and SHA-256 digests to match your trusted assets.
   Relative paths below assume you run from the repository root.

| Role | Reference file | Expected contents |
| --- | --- | --- |
| Detector | `weights/detector/yolov5x.safetensors` | Unfused FP32 YOLOv5x state dictionary |
| Detector architecture | `weights/detector/yolov5x.yaml` | Layer graph, anchors and classes matching the weights |
| Appearance encoder | `weights/reid/net_last.pth` | PyTorch state dictionary matching the Swin model and classifier |
| Encoder settings | `weights/reid/opts.yaml` | Reference values of `use_swin: true`, `nclasses: 751`, `linear_num: 512` |

The example sizes and digests identify specific reference files. To inspect a
local checkpoint on macOS, run the commands below and compare the output with
your trusted source before changing the config.

```bash
wc -c weights/detector/yolov5x.safetensors weights/reid/net_last.pth
shasum -a 256 weights/detector/yolov5x.safetensors weights/reid/net_last.pth
```

A matching hash identifies file contents. Compatibility also requires the
correct architecture and tensor shapes. The reference Re-ID checkpoint is
not distributed, so another trained model can produce different scores.
Use footage you have permission to process and keep the generated galleries,
embeddings and run metadata private.

## Detector

The reference YOLOv5x model uses the [Ultralytics v7.0 release](https://github.com/ultralytics/yolov5/releases/tag/v7.0)
trained on COCO. The runtime selects class 0 (person) after decoding.
The reference conversion exported the unfused model's FP32 state dictionary.
The original release checkpoint contains serialized Python objects. Renaming it
will not convert it to safetensors. Use a trusted tensor export and keep the
[restricted loader](../src/track2gallery/models/safe_load.py) enabled.

## Appearance encoder

The reference model was trained separately using
[Zhedong Zheng's Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch).
The recorded settings specify Swin Base (`swin_base_patch4_window7_224`),
751 classes, Circle loss, domain generalization, batch size 16, learning rate
0.01 and 60 epochs. The training configuration points to a Market-style
directory. The exact training data and backbone initialization revision
have not been independently verified.

Inference resizes RGB crops to 224 × 224 with bicubic interpolation,
applies ImageNet normalization and adds bottleneck features from the original
and horizontally flipped crops. The reference embedding has 512 dimensions
and is L2-normalized before cosine comparison. The default association
threshold is **0.5**. The score must exceed the threshold.

## Reference asset fingerprints

The first entry identifies the original upstream download. The converted
checkpoint and configuration files are local reference assets.

| File | SHA-256 |
| --- | --- |
| `weights/detector/yolov5x.pt` | `9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859` |
| `weights/detector/yolov5x.safetensors` | `42d93bb6628b5aa40d06d336197e98478caaffe73cb59c0d579d854dda7c8337` |
| `weights/detector/yolov5x.yaml` | `80ccdd8f233f4966047259f2a568428fcc0a83b5013210f0e8e6490d5ad124e8` |
| `weights/reid/net_last.pth` | `9b84cf50d7b7e2ace6e49a6ce3970c0b76f0a519a88e574636e08c84c651f03b` |
| `weights/reid/opts.yaml` | `51b36fe8fc99e95f43a706390c9307bde8af8669f1e8dedc24590af380049ee5` |

See [third-party notices](../THIRD_PARTY_NOTICES.md) for the applicable upstream licenses.
