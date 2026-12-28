#!/usr/bin/env python3
"""Ground truth from a run's bag: removed voxels -> phantom-frame point clouds.

  python3 sim_data/scripts/export_gt.py <run_dir>            # run A  -> <run_dir>/gt/
  python3 sim_data/scripts/export_gt.py <run_dir>/baseline/<variant>  # run B

Writes removed_voxels.npz (per event: stamp, indices, phantom points; plus volume info)
and removed_cumulative.ply (all removed voxel centres, phantom frame).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim.bag import (
    image_to_numpy,
    read_messages,
    stamp_s,
    stereo_pairs,
)
from saintsim.checks import motion_start
from saintsim.paths import external
from saintsim.voxels import (
    VolumeInfo,
    indices_to_phantom,
    unique_indices,
    write_ply,
)

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=external)
ap.add_argument("--tol", type=float, default=0.005)
a = ap.parse_args()
topics = yaml.safe_load((a.run_dir / "topics.yaml").read_text())
meta = yaml.safe_load((a.run_dir / "meta.yaml").read_text())
bag = a.run_dir / "bag"
out = external(a.run_dir / "gt")

info, stamps, batches, colors, pose_stamps = None, [], [], [], []
for topic, msg, _ in read_messages(bag, [topics[k] for k in ("voxels_removed", "volume_info", "drill_pose")]):
    if topic == topics["volume_info"]:
        p, q = msg.pose.position, msg.pose.orientation
        info = VolumeInfo(
            np.array([p.x, p.y, p.z]),
            np.array([q.x, q.y, q.z, q.w]),
            np.array(msg.dimensions, dtype=float),
            np.array(msg.voxel_count, dtype=float),
        )
    elif topic == topics["drill_pose"]:
        pose_stamps.append(stamp_s(msg))
    else:
        idx = np.array([[i.x, i.y, i.z] for i in msg.indices], dtype=np.int64).reshape(-1, 3)
        col = np.array([[c.r, c.g, c.b] for c in msg.colors], dtype=float).reshape(-1, 3) * 255
        stamps.append(stamp_s(msg))
        batches.append(idx)
        colors.append(col)

# Drop removals made while the drill moved to its start pose.
start = motion_start(a.run_dir, pose_stamps)
kept = [event for event in zip(stamps, batches, colors) if event[0] >= start]
stamps, batches, colors = map(list, zip(*kept)) if kept else ([], [], [])

if info is None:
    sys.exit(
        "No volume_info in the bag (it is latched: start the recorder with "
        "--qos-profile-overrides-path or start it before AMBF). See README."
    )
if not any(len(batch) for batch in batches):
    sys.exit("No voxels_removed messages: did the drill touch the phantom?")

out.mkdir(parents=True, exist_ok=True)
event_id = np.concatenate([np.full(len(b), i) for i, b in enumerate(batches)])
all_idx = np.vstack(batches)
np.savez_compressed(
    out / "removed_voxels.npz",
    event_stamp=np.array(stamps),
    event_id=event_id,
    indices=all_idx,
    points_phantom=indices_to_phantom(all_idx, info),
    colors=np.vstack(colors),
    volume_position=info.position,
    volume_quat_xyzw=info.quat_xyzw,
    volume_dims=info.dims,
    volume_count=info.count,
)
uniq = unique_indices(batches)
write_ply(out / "removed_cumulative.ply", indices_to_phantom(uniq, info))
print(f"{len(stamps)} events, {len(all_idx)} removals, {len(uniq)} unique voxels -> {out}")
print(f"voxel size {info.voxel_size} (units of the phantom ADF)")

if meta["mode"] == "gt":
    import cv2

    pairs = stereo_pairs(read_messages(bag, list(topics["images"].values())), topics, a.tol)
    target = (stamps[0] + stamps[-1]) / 2
    pair = min(pairs, key=lambda item: abs(item[0] - target), default=None)
    if pair is None:
        sys.exit("No synchronized stereo pair found")
    for side, msg in zip(("left", "right"), pair[2:]):
        if not cv2.imwrite(str(out / f"{side}.png"), image_to_numpy(msg)):
            raise OSError("Cannot save stereo image")
    (out / "stereo_stamps.yaml").write_text(yaml.safe_dump({"left_s": pair[0], "right_s": pair[1]}))
