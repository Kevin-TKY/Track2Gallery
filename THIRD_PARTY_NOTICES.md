# Third-party notices

The [project license](LICENSE) covers Track2Gallery under AGPL-3.0-only.
Upstream components retain their own notices and terms. This repository
does not distribute pretrained checkpoints, training data or the original video.
The [annotated demo](docs/assets/dual-nms-demo.gif) uses footage shared with permission.

## Ultralytics YOLOv5

[Detector implementation](src/track2gallery/models/yolov5.py) ·
[YOLOv5 repository](https://github.com/ultralytics/yolov5) ·
[v7.0 release](https://github.com/ultralytics/yolov5/releases/tag/v7.0)

Track2Gallery implements the YOLOv5x architecture, letterboxing and prediction
decoding in PyTorch and NumPy. The reference detector checkpoint comes from
the v7.0 release. The [v7.0 source license](https://github.com/ultralytics/yolov5/blob/v7.0/LICENSE)
is GPL-3.0. Ultralytics subsequently changed the
[upstream source license](https://github.com/ultralytics/yolov5/blob/master/LICENSE)
to AGPL-3.0. The reference source inspected for this implementation carried
Ultralytics YOLOv5 AGPL-3.0 headers. Its exact revision is unknown.
The checkpoint version identifies the reference weights only.

## Person Re-ID baseline by Zhedong Zheng

[Encoder implementation](src/track2gallery/models/reid.py) ·
[Upstream repository](https://github.com/layumi/Person_reID_baseline_pytorch) ·
[MIT license](https://github.com/layumi/Person_reID_baseline_pytorch/blob/master/LICENSE)

The Swin encoder follows the baseline's inference design, including the
classifier bottleneck, horizontal flip and feature normalization.
Track2Gallery uses a separately trained checkpoint. The
[model guide](docs/models.md) describes the reference training settings.

```
MIT License

Copyright (c) 2018 Zhedong Zheng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Runtime dependencies

[pyproject.toml](pyproject.toml) lists direct dependencies and model extras.
[uv.lock](uv.lock) pins their versions. Each installed distribution includes
its own license information.
