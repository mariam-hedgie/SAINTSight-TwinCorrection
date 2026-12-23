#!/usr/bin/env python3
"""Drill tip position in the tracker/sim world over a whole recording.

tip = marker position + marker rotation * pivot, with the pivot from tf_config_drill.yaml
(marker_body-drill_tip, meters). Time is seconds from the first bag message, as in
bag_to_csv.py. Needs ROS 2 sourced. Writes npz with t, tip (m), marker pose.
"""
import argparse

import numpy as np
import rosbag2_py
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation

TOPIC = "/atracsys/drill_marker/measured_cp"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bag")
    ap.add_argument("tf_config")
    ap.add_argument("out_npz")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.tf_config))
    pv = cfg["TF marker_body-drill_tip"]["transformation"]["position"]
    pivot = np.array([pv["x"], pv["y"], pv["z"]], float)
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag), rosbag2_py.ConverterOptions("", ""))
    t0, ts, pos, quat = None, [], [], []
    while r.has_next():
        topic, data, stamp = r.read_next()
        t0 = stamp if t0 is None else t0
        if topic != TOPIC:
            continue
        p = deserialize_message(data, PoseStamped).pose
        ts.append((stamp - t0) * 1e-9)
        pos.append([p.position.x, p.position.y, p.position.z])
        quat.append([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
    pos, quat = np.array(pos), np.array(quat)
    ok = np.linalg.norm(quat, axis=1) > 0.5  # drop invalid samples (zero quaternion)
    tip = pos + Rotation.from_quat(quat[ok] if ok.all() else np.where(ok[:, None], quat, [0, 0, 0, 1])).apply(pivot)
    np.savez(a.out_npz, t=np.array(ts), tip=tip, pos=pos, quat=quat, valid=ok, pivot=pivot)
    print(f"{len(ts)} poses, {ok.sum()} valid, tip range (m) {tip[ok].min(0).round(3)} to {tip[ok].max(0).round(3)}")


if __name__ == "__main__":
    main()
