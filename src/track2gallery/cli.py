"""Command-line entry point for the development scaffold."""

from argparse import ArgumentParser
from importlib.metadata import version


def main() -> int:
    parser = ArgumentParser(
        prog="track2gallery",
        description="Development scaffold. Video processing is planned for Task 03.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('track2gallery')}"
    )
    parser.parse_args()
    parser.print_help()
    return 0
