"""Minimal YOLOv5 detector used for local person inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from track2gallery.decoded import DecodedFrame, raw_predictions_from_decoded
from track2gallery.filtering.dual_nms import RawPrediction
from track2gallery.models.safe_load import (
    ModelLoadError,
    load_safetensors_checkpoint,
    load_tensor_checkpoint,
    verify_file,
)
from track2gallery.structures import BoundingBox


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ModelLoadError(
            "PyTorch is required for real model inference. Install the models dependency group."
        ) from exc
    return torch, nn


def make_divisible(value: float, divisor: int = 8) -> int:
    return int(math.ceil(value / divisor) * divisor)


def letterbox(
    image: np.ndarray, new_shape: int = 640, stride: int = 32
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize with unchanged aspect ratio and stride-aligned padding."""

    import cv2

    height, width = image.shape[:2]
    ratio = min(new_shape / height, new_shape / width)
    new_unpad = (int(round(width * ratio)), int(round(height * ratio)))
    pad_w = new_shape - new_unpad[0]
    pad_h = new_shape - new_unpad[1]
    pad_w = np.mod(pad_w, stride)
    pad_h = np.mod(pad_h, stride)
    pad_w /= 2
    pad_h /= 2
    if (width, height) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return image, ratio, (pad_w, pad_h)


def scale_boxes_unclipped(
    boxes: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
) -> np.ndarray:
    """Map letterboxed xyxy boxes back to the source image without clipping."""

    scaled = boxes.copy()
    scaled[:, [0, 2]] -= pad[0]
    scaled[:, [1, 3]] -= pad[1]
    scaled[:, :4] /= ratio
    return scaled


def scale_boxes(
    boxes: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    original_shape: tuple[int, int],
) -> np.ndarray:
    """Map letterboxed xyxy boxes back to the source image and clip them."""

    scaled = scale_boxes_unclipped(boxes, ratio, pad)
    height, width = original_shape
    scaled[:, [0, 2]] = scaled[:, [0, 2]].clip(0, width)
    scaled[:, [1, 3]] = scaled[:, [1, 3]].clip(0, height)
    return scaled


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression on xyxy boxes."""

    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return keep


class YOLOv5Detector:
    """Person detector that loads a tensor state dict and never downloads weights."""

    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        *,
        expected_bytes: int | None,
        expected_sha256: str | None,
        imgsz: int = 640,
        confidence_threshold: float = 0.5,
        nms_iou_threshold: float = 0.95,
        classes: tuple[int, ...] = (0,),
        device: str = "cpu",
    ) -> None:
        verify_file(weights_path, expected_bytes, expected_sha256)
        torch, nn = _require_torch()
        if weights_path.suffix == ".safetensors":
            payload = load_safetensors_checkpoint(weights_path)
        else:
            payload = load_tensor_checkpoint(weights_path)
        state = _extract_state_dict(payload)
        self._torch = torch
        self.device = torch.device(device)
        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.classes = classes
        self.model = build_yolov5(config_path, nn, torch)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ModelLoadError(
                "YOLOv5 state dict does not match the reconstructed architecture: "
                f"missing={list(missing)[:8]} unexpected={list(unexpected)[:8]}"
            )
        self.model.to(self.device)
        self.model.eval()
        self.stride = int(self.model.stride.max().item())
        self.inference_calls = 0
        self.frames_inferred = 0
        self.forward_device = ""
        self.architecture = "YOLOv5x"

    def _infer_decoded(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        torch = self._torch
        letterboxed, ratio, pad = letterbox(frame_bgr, self.imgsz, stride=self.stride)
        tensor = letterboxed[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
        batch = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            decoded = self.model(batch)[0]
            self.forward_device = str(decoded.device).split(":")[0]
            prediction = decoded[0].detach().cpu().numpy()
        self.inference_calls += 1
        self.frames_inferred += 1
        return prediction, ratio, pad

    def infer_decoded(self, frame_bgr: np.ndarray, frame_index: int) -> DecodedFrame:
        """Return decoded model rows before class filtering, thresholds or NMS."""

        prediction, ratio, pad = self._infer_decoded(frame_bgr)
        height, width = frame_bgr.shape[:2]
        array = np.asarray(prediction, dtype=np.float32)
        if array.size == 0:
            array = np.zeros((0, 6), dtype=np.float32)
        return DecodedFrame(
            frame_index=frame_index,
            timestamp_ms=None,
            time_source="unknown",
            width=width,
            height=height,
            ratio=float(ratio),
            pad=(float(pad[0]), float(pad[1])),
            predictions=array,
        )

    def predict_raw(self, frame_bgr: np.ndarray, frame_index: int) -> list[RawPrediction]:
        """Return decoded person boxes before confidence filtering or NMS."""

        return raw_predictions_from_decoded(
            self.infer_decoded(frame_bgr, frame_index), self.classes
        )

    def detect(
        self, frame_bgr: np.ndarray, frame_index: int
    ) -> list[tuple[BoundingBox, float]]:
        del frame_index
        prediction, ratio, pad = self._infer_decoded(frame_bgr)
        if prediction.size == 0:
            return []
        obj = prediction[:, 4]
        class_scores = prediction[:, 5:]
        class_ids = class_scores.argmax(axis=1)
        scores = obj * class_scores[np.arange(len(prediction)), class_ids]
        selected = scores >= self.confidence_threshold
        if self.classes:
            selected &= np.isin(class_ids, np.array(self.classes))
        prediction = prediction[selected]
        scores = scores[selected]
        class_ids = class_ids[selected]
        if len(prediction) == 0:
            return []
        boxes = _xywh_to_xyxy(prediction[:, :4])
        keep = nms(boxes, scores, self.nms_iou_threshold)
        boxes = scale_boxes(boxes[keep], ratio, pad, frame_bgr.shape[:2])
        scores = scores[keep]
        results: list[tuple[BoundingBox, float]] = []
        height, width = frame_bgr.shape[:2]
        for box, score in zip(boxes, scores, strict=True):
            x1, y1, x2, y2 = (float(v) for v in box)
            x1 = min(max(x1, 0.0), float(width))
            y1 = min(max(y1, 0.0), float(height))
            x2 = min(max(x2, 0.0), float(width))
            y2 = min(max(y2, 0.0), float(height))
            if x2 <= x1 or y2 <= y1:
                continue
            results.append((BoundingBox(x1, y1, x2, y2), float(score)))
        return results


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = np.empty_like(boxes)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def _extract_state_dict(payload: object) -> dict[str, Any]:
    if (
        isinstance(payload, dict)
        and payload
        and all(hasattr(value, "shape") for value in payload.values())
    ):
        state = dict(payload)
    elif isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = dict(payload["state_dict"])
    else:
        raise ModelLoadError(
            "detector checkpoint is not a tensor state dict; conversion is required"
        )
    stripped: dict[str, Any] = {}
    for key, value in state.items():
        stripped[key[6:] if key.startswith("model.") else key] = value
    return stripped


def build_yolov5(config_path: Path, nn: Any, torch: Any) -> Any:
    """Rebuild a YOLOv5 detection model from a local architecture YAML file."""

    try:
        import yaml
    except ImportError as exc:
        raise ModelLoadError(
            "PyYAML is required to read the detector architecture. "
            "Install the models dependency group."
        ) from exc
    if not config_path.is_file():
        raise ModelLoadError(f"missing detector config: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return DetectionModel(data, nn, torch)


class DetectionModel:
    """YOLOv5 backbone and head assembled from a parsed YAML document."""

    def __init__(self, data: dict[str, Any], nn: Any, torch: Any) -> None:
        self.torch = torch
        self.nn = nn
        self.yaml = data
        self.model, self.save = parse_model(data, nn)
        detect = self.model[-1]
        detect.stride = torch.tensor([8.0, 16.0, 32.0])
        dummy = torch.zeros(1, 3, 256, 256)
        outputs = self.forward(dummy)[1]
        detect.stride = torch.tensor([256 / out.shape[-2] for out in outputs])
        detect.anchors /= detect.stride.view(-1, 1, 1)
        self.stride = detect.stride

    def to(self, device: Any) -> DetectionModel:
        self.model.to(device)
        detect = self.model[-1]
        detect.stride = detect.stride.to(device)
        detect.anchors = detect.anchors.to(device)
        detect.grid = [grid.to(device) for grid in detect.grid]
        detect.anchor_grid = [grid.to(device) for grid in detect.anchor_grid]
        self.stride = detect.stride
        return self

    def eval(self) -> DetectionModel:
        self.model.eval()
        return self

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> Any:
        return self.model.load_state_dict(state, strict=strict)

    def forward(self, x: Any) -> Any:
        saved: list[Any] = []
        for module in self.model:
            if module.f != -1:
                x = (
                    saved[module.f]
                    if isinstance(module.f, int)
                    else [x if index == -1 else saved[index] for index in module.f]
                )
            x = module(x)
            saved.append(x if module.i in self.save else None)
        return x

    def __call__(self, x: Any) -> Any:
        return self.forward(x)


def parse_model(data: dict[str, Any], nn: Any) -> tuple[Any, list[int]]:
    anchors = data["anchors"]
    nc = data["nc"]
    depth_multiple = data["depth_multiple"]
    width_multiple = data["width_multiple"]
    channel_multiple = data.get("channel_multiple") or 8
    anchors_per_layer = len(anchors[0]) // 2
    outputs_per_anchor = anchors_per_layer * (nc + 5)
    layers: list[Any] = []
    save: list[int] = []
    channels = [3]
    out_channels = 3
    modules = {
        "Conv": Conv,
        "C3": C3,
        "SPPF": SPPF,
        "Concat": Concat,
        "Detect": Detect,
        "nn.Upsample": nn.Upsample,
    }
    for index, (source, repeats, name, args) in enumerate(data["backbone"] + data["head"]):
        if name not in modules:
            raise ModelLoadError(f"unsupported YOLOv5 module: {name}")
        module_cls = modules[name]
        resolved = []
        for arg in args:
            if arg == "None":
                resolved.append(None)
            elif isinstance(arg, str) and arg in data:
                resolved.append(data[arg])
            else:
                resolved.append(arg)
        args = resolved
        repeats = max(round(repeats * depth_multiple), 1) if repeats > 1 else repeats
        if module_cls in {Conv, C3, SPPF}:
            in_channels = channels[source]
            out_channels = args[0]
            if out_channels != outputs_per_anchor:
                out_channels = make_divisible(out_channels * width_multiple, channel_multiple)
            args = [in_channels, out_channels, *args[1:]]
            if module_cls is C3:
                args.insert(2, repeats)
                repeats = 1
        elif module_cls is Concat:
            out_channels = sum(channels[item] for item in source)
        elif module_cls is Detect:
            args.append([channels[item] for item in source])
        else:
            out_channels = channels[source]
        built = (
            nn.Sequential(*(_construct(module_cls, args, nn) for _ in range(repeats)))
            if repeats > 1
            else _construct(module_cls, args, nn)
        )
        built.i, built.f = index, source
        save.extend(
            item % index
            for item in ([source] if isinstance(source, int) else source)
            if item != -1
        )
        layers.append(built)
        if index == 0:
            channels = []
        channels.append(out_channels)
    return nn.Sequential(*layers), sorted(save)


def _construct(module_cls: Any, args: list[Any], nn: Any) -> Any:
    if module_cls is nn.Upsample:
        size = args[0] if args else None
        scale = args[1] if len(args) > 1 else None
        mode = args[2] if len(args) > 2 else "nearest"
        kwargs = {"mode": mode}
        if size is not None:
            kwargs["size"] = size
        if scale is not None:
            kwargs["scale_factor"] = scale
        return nn.Upsample(**kwargs)
    return module_cls(*args)


def _nn() -> Any:
    return _require_torch()[1]


class Conv:
    """Created through the factory in parse_model after torch is imported."""

    def __new__(
        cls, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None, g: int = 1
    ):
        nn = _nn()

        class _Conv(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                padding = k // 2 if p is None else p
                self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
                self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
                self.act = nn.SiLU()

            def forward(self, x: Any) -> Any:
                return self.act(self.bn(self.conv(x)))

        return _Conv()


class Bottleneck:
    def __new__(
        cls,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        nn = _nn()
        hidden = int(c2 * e)

        class _Bottleneck(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cv1 = Conv(c1, hidden, 1, 1)
                self.cv2 = Conv(hidden, c2, 3, 1, g=g)
                self.add = shortcut and c1 == c2

            def forward(self, x: Any) -> Any:
                y = self.cv2(self.cv1(x))
                return x + y if self.add else y

        return _Bottleneck()


class C3:
    def __new__(
        cls,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        nn = _nn()
        hidden = int(c2 * e)

        class _C3(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cv1 = Conv(c1, hidden, 1, 1)
                self.cv2 = Conv(c1, hidden, 1, 1)
                self.cv3 = Conv(2 * hidden, c2, 1)
                self.m = nn.Sequential(
                    *(Bottleneck(hidden, hidden, shortcut, g, e=1.0) for _ in range(n))
                )

            def forward(self, x: Any) -> Any:
                torch = _require_torch()[0]
                return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

        return _C3()


class SPPF:
    def __new__(cls, c1: int, c2: int, k: int = 5):
        nn = _nn()
        hidden = c1 // 2

        class _SPPF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cv1 = Conv(c1, hidden, 1, 1)
                self.cv2 = Conv(hidden * 4, c2, 1, 1)
                self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

            def forward(self, x: Any) -> Any:
                torch = _require_torch()[0]
                x = self.cv1(x)
                y1 = self.m(x)
                y2 = self.m(y1)
                return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))

        return _SPPF()


class Concat:
    def __new__(cls, dimension: int = 1):
        nn = _nn()

        class _Concat(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.d = dimension

            def forward(self, x: list[Any]) -> Any:
                torch = _require_torch()[0]
                return torch.cat(x, self.d)

        return _Concat()


class Detect:
    def __new__(cls, nc: int = 80, anchors: tuple = (), ch: tuple = (), inplace: bool = True):
        nn = _nn()
        torch = _require_torch()[0]

        class _Detect(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.nc = nc
                self.no = nc + 5
                self.nl = len(anchors)
                self.na = len(anchors[0]) // 2
                self.grid = [torch.empty(0) for _ in range(self.nl)]
                self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]
                self.register_buffer(
                    "anchors", torch.tensor(anchors).float().view(self.nl, -1, 2)
                )
                self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)
                self.inplace = inplace
                self.stride = torch.tensor([8.0, 16.0, 32.0])

            def forward(self, x: list[Any]) -> Any:
                decoded = []
                raw = []
                for i in range(self.nl):
                    x[i] = self.m[i](x[i])
                    bs, _, ny, nx = x[i].shape
                    x[i] = (
                        x[i]
                        .view(bs, self.na, self.no, ny, nx)
                        .permute(0, 1, 3, 4, 2)
                        .contiguous()
                    )
                    if (
                        self.grid[i].shape[2:4] != x[i].shape[2:4]
                        or self.grid[i].device != x[i].device
                    ):
                        self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                    xy = (xy * 2 + self.grid[i]) * self.stride[i]
                    wh = (wh * 2) ** 2 * self.anchor_grid[i]
                    decoded.append(
                        torch.cat((xy, wh, conf), 4).view(bs, self.na * nx * ny, self.no)
                    )
                    raw.append(x[i])
                return torch.cat(decoded, 1), raw

            def _make_grid(self, nx: int, ny: int, i: int) -> tuple[Any, Any]:
                device = self.anchors[i].device
                dtype = self.anchors[i].dtype
                yv, xv = torch.meshgrid(
                    torch.arange(ny, device=device, dtype=dtype),
                    torch.arange(nx, device=device, dtype=dtype),
                    indexing="ij",
                )
                grid = torch.stack((xv, yv), 2).view(1, 1, ny, nx, 2) - 0.5
                anchor_grid = (self.anchors[i] * self.stride[i]).view(1, self.na, 1, 1, 2)
                return grid, anchor_grid

        return _Detect()
