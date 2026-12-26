"""Swin person Re-ID encoder matching the inspected login checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from track2gallery.models.safe_load import ModelLoadError, load_tensor_checkpoint, verify_file
from track2gallery.structures import BoundingBox, Detection


class SwinReIDEncoder:
    """Extract L2-normalized 512-d appearance vectors from person crops."""

    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        *,
        expected_bytes: int | None,
        expected_sha256: str | None,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        verify_file(weights_path, expected_bytes, expected_sha256)
        try:
            import torch
            import torch.nn as nn
            import yaml
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch, timm and PyYAML are required for Re-ID inference. "
                "Install the models dependency group."
            ) from exc
        try:
            import timm
        except ImportError as exc:
            raise ModelLoadError(
                "timm is required for Re-ID inference. Install the models dependency group."
            ) from exc
        if config_path.is_file():
            options = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        else:
            options = {}
        if options and not options.get("use_swin", False):
            raise ModelLoadError("Re-ID config does not select the Swin encoder")
        nclasses = int(options.get("nclasses", 751))
        linear_num = int(options.get("linear_num", 512))
        payload = load_tensor_checkpoint(weights_path)
        if not isinstance(payload, dict):
            raise ModelLoadError("Re-ID checkpoint must be a state dict")
        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.architecture = "ft_net_swin"
        self.model = _build_swin(timm, nn, nclasses, linear_num)
        missing, unexpected = self.model.load_state_dict(payload, strict=True)
        if missing or unexpected:
            raise ModelLoadError("Re-ID state dict does not match the Swin architecture")
        self.model.to(self.device)
        self.model.eval()
        self.feature_dim = linear_num
        self.encode_calls = 0
        self.forward_calls = 0
        self.forward_device = ""
        self._verify_dummy_forward()

    def _verify_dummy_forward(self) -> None:
        torch = self.torch
        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
        with torch.inference_mode():
            features = self.model(dummy)
        self.forward_device = str(features.device).split(":")[0]
        if tuple(features.shape) != (1, self.feature_dim):
            raise ModelLoadError(f"unexpected Re-ID feature shape: {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise ModelLoadError("Re-ID dummy features are not finite")

    def preprocess_tensor(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        """Return the CPU float32 tensor that will be sent to the encoder."""

        crop = crop_detection(frame_bgr, detection.bbox)
        tensor = preprocess_crop(crop, self.torch)
        return tensor.detach().cpu().numpy().astype(np.float32)

    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        return self.encode_batch([(frame_bgr, detection)])[0]

    def encode_batch(self, items: list[tuple[np.ndarray, Detection]]) -> list[np.ndarray]:
        """Encode crops in batches and return vectors in the original order."""

        if not items:
            return []
        tensors = []
        for frame_bgr, detection in items:
            crop = crop_detection(frame_bgr, detection.bbox)
            tensors.append(preprocess_crop(crop, self.torch).squeeze(0))
        outputs: list[np.ndarray] = []
        for start in range(0, len(tensors), self.batch_size):
            chunk = tensors[start : start + self.batch_size]
            batch = self.torch.stack(chunk, 0).to(self.device)
            flipped = self.torch.flip(batch, dims=[3])
            with self.torch.inference_mode():
                features = self.model(batch) + self.model(flipped)
                features = features / features.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            self.forward_device = str(features.device).split(":")[0]
            self.forward_calls += 2
            outputs.append(features.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(outputs, axis=0)
        vectors: list[np.ndarray] = []
        for row in stacked:
            if row.shape != (self.feature_dim,) or not np.isfinite(row).all():
                raise ModelLoadError("Re-ID produced an invalid feature vector")
            vectors.append(row)
        self.encode_calls += len(vectors)
        return vectors


def crop_detection(frame_bgr: np.ndarray, box: BoundingBox) -> np.ndarray:
    """Crop with floor/ceil bounds limited to the source frame."""

    height, width = frame_bgr.shape[:2]
    x1 = max(0, int(np.floor(box.x1)))
    y1 = max(0, int(np.floor(box.y1)))
    x2 = min(width, int(np.ceil(box.x2)))
    y2 = min(height, int(np.ceil(box.y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("crop box is empty after clipping")
    return frame_bgr[y1:y2, x1:x2]


def preprocess_crop(crop_bgr: np.ndarray, torch: Any) -> Any:
    """Resize a BGR crop to 224x224 RGB and apply ImageNet normalization."""

    from PIL import Image

    rgb = crop_bgr[:, :, ::-1]
    image = Image.fromarray(rgb)
    image = image.resize((224, 224), Image.Resampling.BICUBIC)
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _build_swin(timm: Any, nn: Any, nclasses: int, linear_num: int) -> Any:
    class _SwinReID(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            backbone = timm.create_model(
                "swin_base_patch4_window7_224", pretrained=False, drop_path_rate=0.2
            )
            backbone.head = nn.Sequential()
            self.model = backbone
            self.avgpool1d = nn.AdaptiveAvgPool1d(1)
            self.avgpool2d = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Module()
            self.classifier.add_block = nn.Sequential(
                nn.Linear(1024, linear_num),
                nn.BatchNorm1d(linear_num),
            )
            self.classifier.classifier = nn.Sequential(nn.Linear(linear_num, nclasses))

        def forward(self, x: Any) -> Any:
            features = self.model.forward_features(x)
            if features.dim() == 3:
                features = self.avgpool1d(features.permute(0, 2, 1))
            else:
                features = self.avgpool2d(features.permute(0, 3, 1, 2))
            features = features.view(features.size(0), features.size(1))
            return self.classifier.add_block(features)

    return _SwinReID()
