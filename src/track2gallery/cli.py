"""Command-line entry point for Track2Gallery."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

from track2gallery.pipeline import GalleryBuilder, PipelineError
from track2gallery.settings import ConfigError, load_pipeline_config


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)
    if args.source is None and args.output is None:
        parser.print_help()
        return 0
    if args.source is None or args.output is None:
        print("both --source and --output are required", file=sys.stderr)
        return 1
    try:
        config = load_pipeline_config(args.config, root=Path.cwd())
        for note in config.notes:
            print(note, file=sys.stderr)
        GalleryBuilder(config).run(args.source, args.output)
    except (ConfigError, PipelineError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0
