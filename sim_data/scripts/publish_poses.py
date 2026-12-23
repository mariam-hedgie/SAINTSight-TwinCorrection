#!/usr/bin/env python3
"""Publish a pose CSV (x,y,z,qx,qy,qz,qw) as PoseStamped at 100 Hz, like the upstream
replay script, but with a configurable topic and an optional hold per row (used to
keep each calibration board pose still for several rendered frames).

  python3 sim_data/scripts/publish_poses.py motion.csv --topic /atracsys/drill_marker/measured_cp
  python3 sim_data/scripts/publish_poses.py calib_poses.csv --topic /sim_data/charuco_board/pose --hold 1.0
"""
import argparse
import sys
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from saintsim.poses_csv import read_poses, PERIOD_S  # noqa: E402


class PosePublisher(Node):
    def __init__(self, rows, topic, frame_id, hold_ticks, start_delay_s):
        super().__init__("sim_data_pose_publisher")
        self.pub = self.create_publisher(PoseStamped, topic, 10)
        self.rows, self.hold, self.frame_id = rows, hold_ticks, frame_id
        self.tick, self.delay_ticks = 0, int(start_delay_s / PERIOD_S)
        self.create_timer(PERIOD_S, self.on_timer)
        self.get_logger().info(f"{len(rows)} poses -> {topic} (hold {hold_ticks} ticks)")

    def on_timer(self):
        i = (self.tick - self.delay_ticks) // self.hold
        self.tick += 1
        if i < 0:
            i = 0
        if i >= len(self.rows):
            self.get_logger().info("done")
            raise SystemExit
        x, y, z, qx, qy, qz, qw = self.rows[i]
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()  # CHECK: use_sim_time if AMBF publishes /clock
        m.header.frame_id = self.frame_id
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        m.pose.orientation.x, m.pose.orientation.y = qx, qy
        m.pose.orientation.z, m.pose.orientation.w = qz, qw
        self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--topic", default="/atracsys/drill_marker/measured_cp")
    ap.add_argument("--frame-id", default="atracsys")
    ap.add_argument("--hold", type=float, default=0.0, help="seconds to hold each row")
    ap.add_argument("--start-delay", type=float, default=2.0, help="hold first row before moving")
    a, _ = ap.parse_known_args()
    rclpy.init(args=sys.argv)
    hold = max(1, int(round(a.hold / PERIOD_S)))
    node = PosePublisher(read_poses(a.csv), a.topic, a.frame_id, hold, a.start_delay)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
