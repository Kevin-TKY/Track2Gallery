"""Command-line entry point for Track2Gallery."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

from track2gallery.experiments import (
    ExperimentError,
    precompute_detector_cache,
    resolve_experiment_config,
    run_benchmark,
    run_experiment,
)
from track2gallery.pipeline import PipelineError
from track2gallery.settings import ConfigError


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return _subcommand(args)


def _add_device_arguments(parser: ArgumentParser) -> None:
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--detector-device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--reid-device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--reid-batch-size", type=int)


def _cli_overrides(parsed: object) -> dict[str, object]:
    overrides: dict[str, object] = {}
    device = getattr(parsed, "device", None)
    detector_device = getattr(parsed, "detector_device", None)
    reid_device = getattr(parsed, "reid_device", None)
    batch_size = getattr(parsed, "reid_batch_size", None)
    if device:
        overrides["device"] = device
        overrides["runtime"] = {"device": device}
    if detector_device:
        overrides["detector"] = {"device": detector_device}
    if reid_device or batch_size is not None:
        reid: dict[str, object] = {}
        if reid_device:
            reid["device"] = reid_device
        if batch_size is not None:
            reid["batch_size"] = batch_size
        overrides["reid"] = reid
    return overrides


def _subcommand(argv: list[str]) -> int:
    parser = ArgumentParser(prog="track2gallery", allow_abbrev=False)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('track2gallery')}"
    )
    parser.add_argument("command", choices=["cache", "run", "benchmark"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--cache-mode", choices=["auto", "readonly", "off"], default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    _add_device_arguments(parser)
    if not argv:
        parser.print_help()
        return 0
    parsed = parser.parse_args(argv)
    overrides = _cli_overrides(parsed)
    try:
        if parsed.command == "cache":
            _name, config, _snapshot, _overrides = resolve_experiment_config(
                parsed.config, parsed.experiment, cli_overrides=overrides or None
            )
            result = precompute_detector_cache(parsed.source, config, parsed.cache_dir)
            print(result)
            return 0
        if parsed.command == "run":
            run_dir = run_experiment(
                source=parsed.source,
                shared_config=parsed.config,
                experiment=parsed.experiment,
                output_root=parsed.output_root,
                cache_dir=parsed.cache_dir,
                cache_mode=parsed.cache_mode,
                cli_overrides=overrides or None,
            )
            print(run_dir)
            return 0
        if parsed.configs is None:
            print("benchmark requires --configs", file=sys.stderr)
            return 1
        summary, code = run_benchmark(
            source=parsed.source,
            shared_config=parsed.config,
            experiments_dir=parsed.configs,
            output_root=parsed.output_root,
            cache_dir=parsed.cache_dir,
            cache_mode=parsed.cache_mode,
            cli_overrides=overrides or None,
        )
        print(summary)
        return code
    except (ExperimentError, ConfigError, PipelineError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
