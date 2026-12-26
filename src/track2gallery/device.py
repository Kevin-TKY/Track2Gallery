"""Resolve independent inference devices for detection and Re-ID."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALID_DEVICES = ("auto", "cpu", "mps", "cuda")


class DeviceError(ValueError):
    """Raised when a requested inference device cannot be used."""


@dataclass(frozen=True)
class DeviceSelection:
    """Requested and resolved devices for one pipeline run."""

    global_requested: str
    detector_requested: str
    reid_requested: str
    detector_resolved: str
    reid_resolved: str
    precision: str
    reid_batch_size: int


def cuda_available() -> bool:
    """Return True when a CUDA device can be used."""

    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def mps_available() -> bool:
    """Return True when the PyTorch MPS backend is present and available."""

    try:
        import torch
    except ImportError:
        return False
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    is_available = getattr(backend, "is_available", None)
    return bool(is_available()) if callable(is_available) else False


def mps_built() -> bool:
    """Return True when this PyTorch build includes MPS."""

    try:
        import torch
    except ImportError:
        return False
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    is_built = getattr(backend, "is_built", None)
    return bool(is_built()) if callable(is_built) else False


def resolve_device(requested: str, module: str) -> str:
    """Resolve auto or an explicit device. Unavailable explicit devices fail."""

    if not isinstance(requested, str) or requested.lower() not in VALID_DEVICES:
        raise DeviceError(f"{module}: device must be one of {', '.join(VALID_DEVICES)}")
    name = requested.lower()
    if name == "cpu":
        return "cpu"
    if name == "cuda":
        if not cuda_available():
            raise DeviceError(
                f"{module}: requested cuda, but CUDA is unavailable. "
                "Use cpu or mps, or install a CUDA-enabled PyTorch build."
            )
        return "cuda"
    if name == "mps":
        if not mps_available():
            raise DeviceError(
                f"{module}: requested mps, but MPS is unavailable. "
                "Use cpu, or run an arm64 Python with an MPS-enabled PyTorch build."
            )
        return "mps"
    if cuda_available():
        return "cuda"
    if mps_available():
        return "mps"
    return "cpu"


def choose_requested_device(
    *,
    module_cli: str | None,
    global_cli: str | None,
    module_config: str | None,
    global_config: str | None,
) -> str:
    """Apply CLI and config priority for one module."""

    for value in (module_cli, global_cli, module_config, global_config, "auto"):
        if value is not None and value != "":
            return str(value)
    return "auto"


def resolve_selection(
    *,
    global_config: str | None,
    detector_config: str | None,
    reid_config: str | None,
    precision: str = "float32",
    reid_batch_size: int = 32,
    global_cli: str | None = None,
    detector_cli: str | None = None,
    reid_cli: str | None = None,
) -> DeviceSelection:
    """Resolve detector and Re-ID devices independently."""

    if precision != "float32":
        raise DeviceError("precision must be float32 for this release")
    if isinstance(reid_batch_size, bool) or not isinstance(reid_batch_size, int):
        raise DeviceError("reid.batch_size must be a positive integer")
    if reid_batch_size <= 0:
        raise DeviceError("reid.batch_size must be a positive integer")
    global_requested = choose_requested_device(
        module_cli=None,
        global_cli=global_cli,
        module_config=None,
        global_config=global_config,
    )
    detector_requested = choose_requested_device(
        module_cli=detector_cli,
        global_cli=global_cli,
        module_config=detector_config,
        global_config=global_config,
    )
    reid_requested = choose_requested_device(
        module_cli=reid_cli,
        global_cli=global_cli,
        module_config=reid_config,
        global_config=global_config,
    )
    return DeviceSelection(
        global_requested=global_requested,
        detector_requested=detector_requested,
        reid_requested=reid_requested,
        detector_resolved=resolve_device(detector_requested, "detector"),
        reid_resolved=resolve_device(reid_requested, "reid"),
        precision=precision,
        reid_batch_size=reid_batch_size,
    )


def synchronize(device: str) -> None:
    """Wait for outstanding GPU work on the given resolved device."""

    if device not in {"mps", "cuda"}:
        return
    import torch

    if device == "mps":
        torch.mps.synchronize()
    else:
        torch.cuda.synchronize()


def tensor_device_name(tensor: Any) -> str:
    """Return a stable device name for a tensor."""

    device = getattr(tensor, "device", None)
    if device is None:
        return "unknown"
    return str(device).split(":")[0]


def runtime_report() -> dict[str, object]:
    """Collect interpreter and accelerator versions for run metadata."""

    import platform
    import sys

    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "platform": platform.platform(),
        "macos": platform.mac_ver()[0],
        "torch": None,
        "torchvision": None,
        "mps_built": mps_built(),
        "mps_available": mps_available(),
        "cuda_available": cuda_available(),
    }
    try:
        import torch

        report["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import torchvision

        report["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    return report
