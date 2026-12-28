"""ROS-independent verification of stamps and volume changes."""

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .bag import stamp_s

# Normal cutting peaks near 2 mm. A stuck drill reached 23 mm.
MAX_LAG_MM = 5.0


def snapshot_difference(folder, count=None):
    """Return unique removed (i,j,k) in volume index order from alpha PNG stacks."""

    def planes(name):
        files = sorted((Path(folder) / name).glob("plane*.png"), key=lambda p: int(p.stem[5:]))
        if not files or [int(p.stem[5:]) for p in files] != list(range(len(files))):
            raise ValueError(f"Missing or noncontiguous {name} planes")
        return files

    def occupied(path):
        with Image.open(path) as image:
            if "A" not in image.getbands():
                raise ValueError(f"No alpha channel in {path}")
            return np.asarray(image.getchannel("A"))[::-1, :].T > 127

    before, after = planes("before"), planes("after")
    if len(before) != len(after) or (count is not None and len(before) != count[2]):
        raise ValueError("Slice count mismatch")
    gone = set()
    for k, (first, last) in enumerate(zip(before, after)):
        a, b = occupied(first), occupied(last)
        if a.shape != b.shape or (count is not None and a.shape != tuple(count[:2])):
            raise ValueError("Slice dimensions mismatch")
        if np.any(b & ~a):
            raise ValueError(f"Unexpected new occupancy in plane {k}")
        gone.update((int(i), int(j), k) for i, j in np.argwhere(a & ~b))
    return gone


def settle_poses(folder):
    """Poses published ahead of the motion to move the drill to its start, 0 or 1."""
    meta = Path(folder) / "meta.yaml"
    return int(meta.is_file() and bool(yaml.safe_load(meta.read_text()).get("settle_s")))


def motion_start(folder, pose_stamps):
    """Stamp in seconds of the first motion pose. Earlier removals are not part of the run."""
    skip = settle_poses(folder)
    if not skip:
        return -np.inf
    if len(pose_stamps) <= skip:
        raise ValueError(f"No motion poses after the settle pose in {folder}")
    return pose_stamps[skip]


def max_lag_mm(folder, start, stamps):
    """Largest distance from the drill to its commanded tip once the motion has started.

    The physics log has no system time. Its rows that removed voxels pair one to one with
    the removal messages in the bag, which places the motion start in the log.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the last row is cut short when AMBF is stopped
        log = np.genfromtxt(
            Path(folder) / "physics_log.csv", delimiter=",", names=True, invalid_raise=False
        )
    rows = np.flatnonzero(log["removed"] > 0)
    if len(rows) != len(stamps):
        raise ValueError("Physics log and bag disagree on the number of removals")
    stamps = np.sort(stamps)
    first = np.searchsorted(stamps, start)
    if first == len(stamps):
        raise ValueError("No removal after the motion started")
    begin = log["wall_s"][rows[first]] - (stamps[first] - start)
    return float(log["tip_err_mm"][log["wall_s"] >= begin].max())


def check(folder, mode, topics, rows):
    """Print per-topic header timing in seconds and check volume index equality."""
    images = list(topics["images"].values()) if mode != "baseline" else []
    drilling = mode != "calib"
    pose = topics["drill_pose" if drilling else "board_pose"]
    vox, vol = topics["voxels_removed"], topics["volume_info"]
    timed = images + [pose] + ([vox] if drilling else [])
    required = timed + ([vol] if drilling else [])
    times = defaultdict(list)
    events = []
    count = None
    checks = []

    def report(label, ok):
        print("PASS" if ok else "FAIL", label)
        checks.append(bool(ok))

    for topic, msg, received in rows:
        times[topic].append(stamp_s(msg) if hasattr(msg, "header") else received * 1e-9)
        if topic == vox:
            events.append((stamp_s(msg), msg.indices))
        elif topic == vol:
            count = tuple(map(int, msg.voxel_count))
    for name in sorted(set(required) | set(times)):
        ts = np.asarray(times[name])
        gaps = np.diff(ts)
        span = np.ptp(ts) if ts.size else 0
        rate = f"{len(gaps) / span:.2f} Hz" if span else "n/a Hz"
        bounds = f"{ts.min():.9f}..{ts.max():.9f} s" if ts.size else "empty"
        print(f"{name}  n={len(ts)}  {rate}  {bounds}  max gap={gaps.max(initial=0.0):.6f} s")
        if name in required:
            report(f"{name} present", len(ts) > 0)
        if name in timed:
            report(
                f"{name} valid stamps",
                len(ts) > 0 and np.isfinite(ts).all() and ts.min() > 0 and (gaps >= 0).all(),
            )
    report(
        "CameraInfo excluded",
        not any("CameraInfo" in k or k in topics["camera_info"].values() for k in times),
    )
    report(
        "common header time range",
        all(times[k] for k in timed)
        and max(min(times[k]) for k in timed) <= min(max(times[k]) for k in timed),
    )
    if drilling:
        # Removals made while the drill moved to its start are already in the before snapshot.
        start = motion_start(folder, times[pose])
        removed = {(p.x, p.y, p.z) for t, indices in events if t >= start for p in indices}
        report("nonempty removal set", len(removed) > 0)
        if settle_poses(folder):
            try:
                lag = max_lag_mm(folder, start, [t for t, _ in events])
                report(
                    f"drill follows its commanded tip, at most {lag:.2f} mm behind",
                    lag <= MAX_LAG_MM,
                )
            except (ValueError, OSError) as exc:
                report(f"cannot confirm the drill followed its commanded tip: {exc}", False)
        try:
            saved = snapshot_difference(folder, count)
            report(
                f"snapshot agreement, missing from bag={len(saved - removed)}, extra in bag={len(removed - saved)}",
                saved == removed,
            )
        except (ValueError, OSError) as exc:
            report(f"cannot confirm completeness: {exc}", False)
    return all(checks)


def camera_matches(msg, truth, side):
    """Compare image size and projection intrinsics in px against the sealed rig."""
    return [msg.width, msg.height] == truth["image_size"] and np.allclose(
        np.asarray(msg.k).reshape(3, 3), truth["K_" + side], rtol=0, atol=0.01
    )
