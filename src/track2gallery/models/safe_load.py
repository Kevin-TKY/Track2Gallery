"""Hash checks and restricted checkpoint loading."""

from __future__ import annotations

import hashlib
from pathlib import Path


class ModelLoadError(RuntimeError):
    """Raised when a local model cannot be verified or loaded safely."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file, reading it in chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, expected_bytes: int | None, expected_sha256: str | None) -> None:
    """Confirm that a local file matches the configured size and digest."""

    if not path.is_file():
        raise ModelLoadError(f"missing model file: {path}")
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise ModelLoadError(f"unexpected size for {path}: {size} != {expected_bytes}")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ModelLoadError(f"SHA-256 mismatch for {path}")


def load_tensor_checkpoint(path: Path) -> object:
    """Load a checkpoint with weights_only=True and refuse unrestricted pickle."""

    try:
        import torch
    except ImportError as exc:
        raise ModelLoadError(
            "PyTorch is required for real model inference. Install the models dependency group."
        ) from exc
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(
            f"{path} cannot be loaded with weights_only=True. "
            "Convert the checkpoint to a tensor state dict in a trusted environment "
            "instead of disabling the loader restriction."
        ) from exc


def load_safetensors_checkpoint(path: Path) -> dict[str, object]:
    """Load a tensor state dict from a safetensors file."""

    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ModelLoadError(
            "safetensors is required to load converted detector weights. "
            "Install the models dependency group."
        ) from exc
    try:
        payload = load_file(str(path), device="cpu")
    except Exception as exc:
        raise ModelLoadError(f"{path} cannot be loaded as safetensors") from exc
    if not payload:
        raise ModelLoadError(f"{path} does not contain any tensors")
    return payload
