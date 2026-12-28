"""Removed voxel indices -> ground-truth points in the phantom (volume) frame.

volumetric_drilling publishes:
  voxels_removed (Voxels): header + indices (x, y, z ints) per physics step
  volume_info (VolumeInfo, latched): volume local pose, dimensions (3), voxel_count (3)

Assumed mapping (CHECK before trusting GT, see DESIGN.md "Open checks"):
  the volume spans [-dims/2, +dims/2] in its own frame (CHAI3D cVoxelObject corners),
  voxel i has its centre at -dims/2 + (i + 0.5) * dims / count.
Units are whatever the phantom ADF uses (SI for the SAINT phantoms, CHECK per phantom).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class VolumeInfo:
    position: np.ndarray       # (3,) volume pose in its parent frame
    quat_xyzw: np.ndarray      # (4,)
    dims: np.ndarray           # (3,) physical size
    count: np.ndarray          # (3,) voxels per axis

    @property
    def voxel_size(self) -> np.ndarray:
        return self.dims / self.count


def indices_to_phantom(indices: np.ndarray, info: VolumeInfo) -> np.ndarray:
    """(N, 3) integer voxel indices -> (N, 3) voxel centres in the phantom frame."""
    idx = np.asarray(indices, dtype=np.float64).reshape(-1, 3)
    return -info.dims / 2.0 + (idx + 0.5) * info.voxel_size


def quat_to_R(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def phantom_to_parent(points: np.ndarray, info: VolumeInfo) -> np.ndarray:
    """Phantom-frame points -> the volume's parent frame (world if the volume has no parent)."""
    return points @ quat_to_R(info.quat_xyzw).T + info.position


def unique_indices(index_batches: list[np.ndarray]) -> np.ndarray:
    """Union of removed voxels over a run (a voxel is only removed once, but be safe)."""
    if not index_batches:
        return np.zeros((0, 3), dtype=np.int64)
    return np.unique(np.vstack(index_batches).astype(np.int64), axis=0)


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """ASCII PLY, readable by Open3D, CloudCompare and MeshLab."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property double x\nproperty double y\nproperty double z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if colors is None:
            np.savetxt(f, pts, fmt="%.9g")
        else:
            c = np.clip(np.asarray(colors)[:, :3], 0, 255).astype(np.uint8)
            for p, cc in zip(pts, c):
                f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {cc[0]} {cc[1]} {cc[2]}\n")
