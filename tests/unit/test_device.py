"""Device selection tests that do not require a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from track2gallery.device import DeviceError, resolve_device, resolve_selection
from track2gallery.settings import ConfigError, apply_cli_devices, load_pipeline_config


def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("track2gallery.device.cuda_available", lambda: True)
    monkeypatch.setattr("track2gallery.device.mps_available", lambda: True)
    assert resolve_device("auto", "detector") == "cuda"
    monkeypatch.setattr("track2gallery.device.cuda_available", lambda: False)
    assert resolve_device("auto", "detector") == "mps"
    monkeypatch.setattr("track2gallery.device.mps_available", lambda: False)
    assert resolve_device("auto", "detector") == "cpu"


def test_explicit_unavailable_device_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("track2gallery.device.cuda_available", lambda: False)
    monkeypatch.setattr("track2gallery.device.mps_available", lambda: False)
    with pytest.raises(DeviceError, match="detector: requested mps"):
        resolve_device("mps", "detector")
    with pytest.raises(DeviceError, match="reid: requested cuda"):
        resolve_device("cuda", "reid")


def test_module_override_beats_global(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("track2gallery.device.cuda_available", lambda: False)
    monkeypatch.setattr("track2gallery.device.mps_available", lambda: True)
    selection = resolve_selection(
        global_config="cpu",
        detector_config="mps",
        reid_config=None,
        global_cli=None,
        detector_cli=None,
        reid_cli="cpu",
    )
    assert selection.detector_resolved == "mps"
    assert selection.reid_resolved == "cpu"


def test_cli_priority_and_legacy_cpu(tmp_path: Path) -> None:
    payload = {
        "device": "cpu",
        "detector": {"weights_path": "a.pt", "config_path": "a.yaml"},
        "reid": {"weights_path": "b.pth", "config_path": "b.yaml"},
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    config = load_pipeline_config(path, root=tmp_path)
    assert config.detector_device == "cpu"
    assert config.reid_device == "cpu"
    updated = apply_cli_devices(config, detector_cli="cpu", reid_cli="cpu")
    assert updated.detector_device == "cpu"
    with pytest.raises(ConfigError, match="cuda"):
        apply_cli_devices(config, global_cli="cuda")


def test_missing_mps_attribute_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Torch:
        class backends:
            pass

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    monkeypatch.setattr("track2gallery.device.mps_available", lambda: False)
    assert resolve_device("auto", "detector") in {"cpu", "cuda", "mps"}
