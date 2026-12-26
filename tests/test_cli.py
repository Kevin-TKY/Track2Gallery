import subprocess
import sys
from importlib.metadata import version

import pytest


@pytest.mark.parametrize(
    "command", [["track2gallery"], [sys.executable, "-m", "track2gallery"]]
)
def test_version(command, tmp_path):
    result = subprocess.run(
        [*command, "--version"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == f"track2gallery {version('track2gallery')}"


def test_help(tmp_path):
    result = subprocess.run(
        ["track2gallery", "--help"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "--version" in result.stdout
