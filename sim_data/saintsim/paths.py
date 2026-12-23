"""Shared paths for local and VM runs."""

import os
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
REPO = SIM.parent
SAINT = Path(
    os.getenv("SAINT_DIR", REPO.parent / "ros_ws/src/saint/volumetric_drilling_saint")
).resolve()
ASSETS = SAINT / "resources/ros2_test_assets"
PHANTOM = ASSETS / "phantom01"


def external(path):
    """Resolve an output path, refusing repo paths including symlinks."""
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(REPO):
        raise ValueError(f"Output must be outside {REPO}: {path}")
    return path
