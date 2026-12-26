# Third-party notices

Track2Gallery is licensed under the GNU Affero General Public License v3.0 only.
See [LICENSE](LICENSE). This file records upstream projects, licenses and how
they are used. It is not a claim that local model weights may be redistributed.

## Ultralytics YOLOv5

- Project: [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- License: GNU Affero General Public License v3.0
- Use in this repository: the person-detector architecture and preprocessing
  were independently reimplemented from the inspected legacy inference path.
  The vendored YOLOv5 source tree is not copied into Track2Gallery.
- Local weights: `yolov5x.pt` was converted once, with owner authorization, to
  `yolov5x.safetensors`. The original checkpoint is preserved unchanged.
- Notices: legacy YOLOv5 files carry `Ultralytics YOLOv5 🚀, AGPL-3.0 license`.

## Layumi Person_reID_baseline_pytorch

- Project: [https://github.com/layumi/Person_reID_baseline_pytorch](https://github.com/layumi/Person_reID_baseline_pytorch)
- License: MIT License
- Copyright: Copyright (c) 2018 Zhedong Zheng
- Use in this repository: the login Re-ID encoder, Swin backbone wiring,
  ImageNet normalization and cosine scoring follow the inspected baseline.
  Training scripts and the upstream repository are not copied here.
- Local weights: `net_last.pth` from `swin_p0.5_circle_w5_b16_lr0.01_DG`.

MIT License text from the adapted legacy inference files:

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

## Runtime libraries

These packages are installed from their published distributions. Their own
licenses apply to those packages.

| Package | Role | Typical license |
| --- | --- | --- |
| NumPy | array operations | BSD-3-Clause |
| OpenCV | video decode and letterbox | Apache-2.0 |
| Pillow | JPEG export and Re-ID resize | HPND |
| PyTorch | tensor inference | BSD-3-Clause |
| torchvision | installed with the models group | BSD-3-Clause |
| timm | Swin backbone | Apache-2.0 |
| safetensors | converted detector weights | Apache-2.0 |
| PyYAML | architecture and Re-ID config | MIT |

Training provenance, dataset licenses and redistribution rights for the local
checkpoints remain unverified unless separately documented.
