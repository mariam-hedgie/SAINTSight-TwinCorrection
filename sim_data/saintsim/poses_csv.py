"""CSV poses in m, xyzw. Drill marker body or board in W. Time in seconds."""

import csv
from pathlib import Path

import numpy as np

HEADER = "x,y,z,rx,ry,rz,rw"
PERIOD_S = 0.01


def validate(t, poses):
    """Check finite N×7 poses in m, unit xyzw and increasing seconds."""
    if poses.shape != (len(t), 7) or not len(t) or not np.isfinite(poses).all():
        raise ValueError("Expected nonempty finite N x 7 poses")
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Times must be finite and strictly increasing")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5):
        raise ValueError("Invalid quaternion norm")


def read_timed(path):
    """Read seconds and N×7 W poses (m, xyzw). Use 100 Hz only if t is absent."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [[s.strip() for s in r] for r in csv.reader(stream) if any(s.strip() for s in r)]
    if not rows:
        raise ValueError("Empty trajectory")
    keys = HEADER.split(",")
    names = [s.lower() for s in rows[0]]
    if "x" in names:
        rows.pop(0)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate CSV fields")
        if "qx" in names:
            keys = keys[:3] + ["qx", "qy", "qz", "qw"]
    else:
        names = keys
    if not rows or any(len(row) != len(names) for row in rows):
        raise ValueError("Missing rows or incorrect field count")
    columns = [names.index(k) for k in keys]
    poses = np.array([[float(row[i]) for i in columns] for row in rows])
    t = (
        np.array([float(row[names.index("t")]) for row in rows])
        if "t" in names
        else np.arange(len(rows)) * PERIOD_S
    )
    validate(t, poses)
    return t, poses


def clip(t, poses, start=0.0, duration=None):
    """Half-open interval relative to first sample, retaining original seconds and W poses."""
    if (
        not np.isfinite(start)
        or start < 0
        or (duration is not None and (not np.isfinite(duration) or duration <= 0))
    ):
        raise ValueError("Invalid clip start or duration")
    lo = t[0] + start
    keep = (t >= lo) & (t < (lo + duration if duration is not None else np.inf))
    if not keep.any():
        raise ValueError("Empty clip")
    return t[keep], poses[keep]


def read_poses(path):
    """Return N×7 W poses (m, xyzw) without times."""
    return read_timed(path)[1]


def write_poses(path, poses, t=None):
    """Write W poses in m, xyzw and optional seconds, using the replay header."""
    path = Path(path)
    poses = np.asarray(poses, dtype=float)
    validate(np.arange(len(poses)) if t is None else np.asarray(t), poses)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        poses if t is None else np.column_stack((t, poses)),
        delimiter=",",
        header=HEADER if t is None else "t," + HEADER,
        comments="",
        fmt="%.17g",
    )
