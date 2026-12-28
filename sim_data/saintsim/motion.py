"""Scripted drill paths, written as marker-pose CSVs the upstream replay script can publish.

Paths are generated for the drill TIP, then converted to MARKER poses with the fixed
marker->tip transform from the tf_config used by the run (pivot calibration), so the
simulated tip follows the path exactly. Orientation is held constant.

All lengths in metres, frames as in the tracker/world frame AMBF receives.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .poses_csv import PERIOD_S


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _basis(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to axis, plus the axis itself."""
    a = _unit(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(a, helper))
    return u, np.cross(a, u), a


def line_plunge(entry, direction, depth_m, speed_mps, dwell_s=1.0) -> np.ndarray:
    """Straight plunge from entry along direction to depth, then back out."""
    n_in = max(2, int(round(depth_m / speed_mps / PERIOD_S)))
    s = np.linspace(0.0, depth_m, n_in)
    d = _unit(direction)
    path_in = np.asarray(entry) + s[:, None] * d
    dwell = np.repeat(path_in[-1:], int(dwell_s / PERIOD_S), axis=0)
    return np.vstack([path_in, dwell, path_in[::-1]])


def spiral(entry, axis, radius_m, pitch_m, turns, speed_mps) -> np.ndarray:
    """Spiral milling: circles of radius around axis, advancing pitch per turn."""
    u, v, a = _basis(axis)
    length = turns * np.hypot(2 * np.pi * radius_m, pitch_m)
    n = max(2, int(round(length / speed_mps / PERIOD_S)))
    t = np.linspace(0.0, turns * 2 * np.pi, n)
    return (np.asarray(entry) + radius_m * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
            + (pitch_m * t / (2 * np.pi))[:, None] * a)


def sinusoid(center, direction, amplitude_m, freq_hz, duration_s) -> np.ndarray:
    """Slow sinusoid along one direction (for the image/tracker sync peak check)."""
    n = int(round(duration_s / PERIOD_S))
    t = np.arange(n) * PERIOD_S
    return np.asarray(center) + (amplitude_m * np.sin(2 * np.pi * freq_hz * t))[:, None] * _unit(direction)


def tip_path_to_marker_poses(tip_xyz: np.ndarray, tip_quat_xyzw, marker_T_tip: np.ndarray) -> np.ndarray:
    """Tip positions + fixed tip orientation -> (N, 7) marker poses x,y,z,qx,qy,qz,qw.

    marker_T_tip: 4x4 transform of the tip in the marker frame (tf_config "marker-drill_tip").
    """
    R_tip = Rotation.from_quat(tip_quat_xyzw).as_matrix()
    tip_T_marker = np.linalg.inv(marker_T_tip)
    out = np.empty((len(tip_xyz), 7))
    for i, p in enumerate(tip_xyz):
        world_T_tip = np.eye(4)
        world_T_tip[:3, :3], world_T_tip[:3, 3] = R_tip, p
        world_T_marker = world_T_tip @ tip_T_marker
        out[i, :3] = world_T_marker[:3, 3]
        out[i, 3:] = Rotation.from_matrix(world_T_marker[:3, :3]).as_quat()
    return out


def transform_from_tf_entry(position: dict, orientation_rpy: dict) -> np.ndarray:
    """4x4 from an ambf_tf_plugin FIXED entry ({x,y,z}, {r,p,y})."""
    # CHECK: AMBF rpy convention (assumed extrinsic xyz = intrinsic ZYX).
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [orientation_rpy["r"], orientation_rpy["p"], orientation_rpy["y"]]).as_matrix()
    T[:3, 3] = [position["x"], position["y"], position["z"]]
    return T
