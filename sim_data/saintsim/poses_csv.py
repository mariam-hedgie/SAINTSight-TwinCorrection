"""Read/write drill pose CSVs in the format volumetric_drilling's replay script reads:
rows of x, y, z, qx, qy, qz, qw (header row "x,..." optional), one row per 10 ms.
These are poses of the drill marker in the tracker/world frame, published on
/atracsys/drill_marker/measured_cp by scripts/ros2_tools/publish_recorded_data_ros2.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HEADER = "x,y,z,qx,qy,qz,qw"
PERIOD_S = 0.01  # upstream publisher's timer


def read_poses(path: Path) -> np.ndarray:
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0] or parts[0].lower() == "x":
            continue
        rows.append([float(p) for p in parts[:7]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 7)


def write_poses(path: Path, poses: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(poses).reshape(-1, 7), delimiter=",", header=HEADER,
               comments="", fmt="%.9g")
