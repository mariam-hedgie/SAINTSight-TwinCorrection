#!/usr/bin/env python3
"""Replay W_T_marker or W_T_board (m, xyzw) by elapsed seconds with system-time ROS headers."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.paths import external
from saintsim.poses_csv import PERIOD_S, read_timed

SERVICE = "/ambf/env/volumetric_drilling/save_volume"


def snapshot(node, path):
    """Block until a complete volume has been written to an absolute external path."""
    import rclpy
    from volumetric_drilling_msgs.srv import SaveVolume

    if path.exists():
        raise FileExistsError(path)
    client = node.create_client(SaveVolume, SERVICE)
    if not client.wait_for_service(timeout_sec=30):
        raise RuntimeError(f"Missing {SERVICE}")
    future = client.call_async(SaveVolume.Request(output_dir=str(path)))
    rclpy.spin_until_future_complete(node, future, timeout_sec=180)
    result = future.result()
    if (
        not result
        or not result.success
        or not result.num_slices
        or len(list(path.glob("plane*.png"))) != result.num_slices
    ):
        raise RuntimeError(f"Incomplete snapshot {path}: {result}")
    print(result.message)


def schedule(t, hold):
    """Elapsed seconds and row indices. Re-publish stationary board poses during each hold."""
    if hold > 0:
        ticks = max(1, round(hold / PERIOD_S))
        return np.arange(len(t) * ticks) * (hold / ticks), np.repeat(np.arange(len(t)), ticks)
    return t - t[0], np.arange(len(t))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--topic", default="/atracsys/drill_marker/measured_cp")
    ap.add_argument("--frame-id", default="atracsys")
    ap.add_argument("--hold", type=float, default=0.0)
    ap.add_argument(
        "--start-delay", type=float, default=2.0, help="silent seconds before the first pose"
    )
    ap.add_argument(
        "--settle",
        type=float,
        default=0.0,
        help="publish the first pose and wait this many seconds before the before snapshot",
    )
    ap.add_argument("--snapshots", type=external)
    a = ap.parse_args()
    import rclpy
    from geometry_msgs.msg import PoseStamped

    t, poses = read_timed(a.csv)
    elapsed, indices = schedule(t, a.hold)
    rclpy.init(args=[])
    node = rclpy.create_node("sim_data_pose_publisher")
    try:
        pub = node.create_publisher(PoseStamped, a.topic, 10)
        deadline = time.monotonic() + 30
        while pub.get_subscription_count() < 1:
            if time.monotonic() > deadline:
                raise RuntimeError(f"No subscriber on {a.topic}")
            time.sleep(0.1)
        time.sleep(a.start_delay)

        def send(i):
            x, y, z, qx, qy, qz, qw = poses[i].tolist()
            msg = PoseStamped()
            msg.header.frame_id = a.frame_id
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
            q = msg.pose.orientation
            q.x, q.y, q.z, q.w = qx, qy, qz, qw
            pub.publish(msg)

        # The jump from the spawn point can cut bone, so finish it before the run starts.
        if a.settle > 0:
            send(0)
            time.sleep(a.settle)
        if a.snapshots:
            snapshot(node, a.snapshots / "before")
        start = time.monotonic()
        for due, i in zip(elapsed, indices):
            time.sleep(max(0.0, start + due - time.monotonic()))
            send(i)
        time.sleep(3.0)
        if a.snapshots:
            snapshot(node, a.snapshots / "after")
        print("done")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
