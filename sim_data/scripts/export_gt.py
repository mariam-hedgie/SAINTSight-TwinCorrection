#!/usr/bin/env python3
"""Ground truth from a run's bag: removed voxels -> phantom-frame point clouds.

  python3 sim_data/scripts/export_gt.py <run_dir>            # run A  -> <run_dir>/gt/
  python3 sim_data/scripts/export_gt.py <run_dir> --baseline # run B  -> <run_dir>/baseline/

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
from saintsim.bag import read_messages, stamp_s  # noqa: E402
from saintsim.voxels import VolumeInfo, indices_to_phantom, unique_indices, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("--baseline", action="store_true")
a = ap.parse_args()
topics = yaml.safe_load((HERE / "config/topics.yaml").read_text())
bag = a.run_dir / ("baseline/bag" if a.baseline else "bag")
out = a.run_dir / ("baseline" if a.baseline else "gt")

info, stamps, batches, colors = None, [], [], []
for topic, msg, _ in read_messages(bag, [topics["voxels_removed"], topics["volume_info"]]):
    if topic == topics["volume_info"]:
        p, q = msg.pose.position, msg.pose.orientation
        info = VolumeInfo(np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w]),
                          np.array(msg.dimensions, dtype=float), np.array(msg.voxel_count, dtype=float))
    else:
        idx = np.array([[i.x, i.y, i.z] for i in msg.indices], dtype=np.int64).reshape(-1, 3)
        col = np.array([[c.r, c.g, c.b] for c in msg.colors], dtype=float).reshape(-1, 3) * 255
        stamps.append(stamp_s(msg)); batches.append(idx); colors.append(col)

if info is None:
    sys.exit("No volume_info in the bag (it is latched: start the recorder with "
             "--qos-profile-overrides-path or start it before AMBF). See README.")
if not batches:
    sys.exit("No voxels_removed messages: did the drill touch the phantom?")

out.mkdir(parents=True, exist_ok=True)
event_id = np.concatenate([np.full(len(b), i) for i, b in enumerate(batches)])
all_idx = np.vstack(batches)
np.savez_compressed(
    out / "removed_voxels.npz",
    event_stamp=np.array(stamps), event_id=event_id, indices=all_idx,
    points_phantom=indices_to_phantom(all_idx, info), colors=np.vstack(colors),
    volume_position=info.position, volume_quat_xyzw=info.quat_xyzw,
    volume_dims=info.dims, volume_count=info.count,
)
uniq = unique_indices(batches)
write_ply(out / "removed_cumulative.ply", indices_to_phantom(uniq, info))
print(f"{len(stamps)} events, {len(all_idx)} removals, {len(uniq)} unique voxels -> {out}")
print(f"voxel size {info.voxel_size} (units of the phantom ADF)")
