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
from track2gallery.pipeline import GalleryBuilder, PipelineError
from track2gallery.settings import ConfigError, load_pipeline_config


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"cache", "run", "benchmark"}:
        return _subcommand(args)
    return _legacy(args)


def _legacy(argv: list[str]) -> int:
    parser = ArgumentParser(
        prog="track2gallery",
        description="Build a per-person JPEG gallery from one video.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('track2gallery')}"
    )
    parser.add_argument("--source", type=Path, help="input video path")
    parser.add_argument("--output", type=Path, help="empty output directory")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models.local.json"),
        help="local model and pipeline configuration",
    )
    parsed = parser.parse_args(argv)
    if parsed.source is None and parsed.output is None:
        parser.print_help()
        return 0
    if parsed.source is None or parsed.output is None:
        print("both --source and --output are required", file=sys.stderr)
        return 1
    try:
        config = load_pipeline_config(parsed.config, root=Path.cwd())
        for note in config.notes:
            print(note, file=sys.stderr)
        GalleryBuilder(config).run(parsed.source, parsed.output)
    except (ConfigError, PipelineError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _subcommand(argv: list[str]) -> int:
    parser = ArgumentParser(prog="track2gallery")
    parser.add_argument("command", choices=["cache", "run", "benchmark"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--cache-mode", choices=["auto", "readonly", "off"], default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parsed = parser.parse_args(argv)
    try:
        if parsed.command == "cache":
            _name, config, _snapshot, _overrides = resolve_experiment_config(
                parsed.config, parsed.experiment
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
        )
        print(summary)
        return code
    except (ExperimentError, ConfigError, PipelineError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
