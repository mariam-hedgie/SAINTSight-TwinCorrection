#!/usr/bin/env python3
"""Clip the drill marker poses out of a ROS 2 bag into a CSV for run_replay.py.

--start is the drilling start in seconds from the beginning of the bag. Find it
in the recording's video, and allow for any offset between video and bag start.
ROS 1 .bag files must be converted to ROS 2 first.
"""
import argparse
import csv

import rosbag2_py
from geometry_msgs.msg import PoseStamped
from rclpy.serialization import deserialize_message


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bag", help="bag folder or .mcap/.db3 file")
    ap.add_argument("out_csv")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--topic", default="/atracsys/drill_marker/measured_cp")
    args = ap.parse_args()

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=args.bag),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if types.get(args.topic) != "geometry_msgs/msg/PoseStamped":
        raise SystemExit(f"No PoseStamped topic {args.topic}. Topics in bag: {types}")

    t0 = None
    rows = []
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if t0 is None:
            t0 = stamp  # first message on any topic
        t = (stamp - t0) * 1e-9
        if topic != args.topic or not args.start <= t < args.start + args.duration:
            continue
        p = deserialize_message(data, PoseStamped).pose
        rows.append([t - args.start, p.position.x, p.position.y, p.position.z,
                     p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])

    if not rows:
        raise SystemExit("No poses in that time window.")
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "z", "rx", "ry", "rz", "rw"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} poses covering {rows[-1][0] - rows[0][0]:.2f} s to {args.out_csv}")


if __name__ == "__main__":
    main()
