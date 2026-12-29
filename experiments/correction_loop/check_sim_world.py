#!/usr/bin/env python3
"""Is /atracsys/drill_marker/measured_cp expressed in the tower marker frame?

Tests inverse(tower_marker/measured_cp) * drill_marker/local/measured_cp against
drill_marker/measured_cp, taking "local" to be the tracker frame. Needs ROS 2 sourced.

  python3 check_sim_world.py <bag folder>
"""
import sys

import numpy as np
import rosbag2_py
from geometry_msgs.msg import PoseStamped
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation

NAMES = {
    "/atracsys/drill_marker/measured_cp": "drill",
    "/atracsys/drill_marker/local/measured_cp": "local",
    "/atracsys/tower_marker/measured_cp": "tower",
}


def read(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag), rosbag2_py.ConverterOptions("", ""))
    rows = {k: [] for k in NAMES.values()}
    while r.has_next():
        topic, data, received = r.read_next()
        if topic not in NAMES:
            continue
        m = deserialize_message(data, PoseStamped)
        p, q = m.pose.position, m.pose.orientation
        if np.linalg.norm([q.x, q.y, q.z, q.w]) < 0.5:
            continue  # invalid sample
        # Bag receive time: the header stamps of these topics need not share a clock.
        rows[NAMES[topic]].append([received * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    return {k: np.array(sorted(v)) for k, v in rows.items()}


def nearest(a, t):
    i = np.clip(np.searchsorted(a[:, 0], t), 1, len(a) - 1)
    i -= t - a[i - 1, 0] < a[i, 0] - t
    return a[i], np.abs(a[i, 0] - t)


def main():
    d = read(sys.argv[1])
    for k, v in d.items():
        print(f"{k}: {len(v)} poses" + (f", median position (m) {np.median(v[:, 1:4], 0).round(4)}" if len(v) else ""))
    if not all(len(v) for v in d.values()):
        sys.exit("A topic is missing")
    drill = d["drill"]
    local, dt_local = nearest(d["local"], drill[:, 0])
    tower, dt_tower = nearest(d["tower"], drill[:, 0])
    keep = (dt_local < 0.01) & (dt_tower < 0.05)
    print(f"matched {keep.sum()} of {len(keep)} drill samples (local gap median {np.median(dt_local) * 1000:.1f} ms, "
          f"tower gap median {np.median(dt_tower) * 1000:.1f} ms)")
    if not keep.any():
        sys.exit("No samples matched in time")
    drill, local, tower = drill[keep], local[keep], tower[keep]
    inv = Rotation.from_quat(tower[:, 4:]).inv()
    pos = inv.apply(local[:, 1:4] - tower[:, 1:4])
    rot = inv * Rotation.from_quat(local[:, 4:])
    for name, p, q in (("inverse(tower) * local", pos, rot),
                       ("local unchanged", local[:, 1:4], Rotation.from_quat(local[:, 4:]))):
        dp = np.linalg.norm(p - drill[:, 1:4], axis=1) * 1000
        dr = np.degrees((q.inv() * Rotation.from_quat(drill[:, 4:])).magnitude())
        print(f"{name} vs drill, {len(drill)} samples: position mm median {np.median(dp):.3f} "
              f"p99 {np.percentile(dp, 99):.3f}; rotation deg median {np.median(dr):.3f} p99 {np.percentile(dr, 99):.3f}")


if __name__ == "__main__":
    main()
