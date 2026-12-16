#!/usr/bin/env python3
"""Launch AMBF, replay a marker trajectory, save the volume before and after.

Needs ROS 2 and the SAINT workspace sourced, and a display (WSLg is enough).
The settings come from an experiment folder (its config/ and phantom/). Local copies
of launch.yaml and tf_config.yaml are written to out_dir; nothing else is edited.
"""
import argparse
import csv
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from volumetric_drilling_msgs.srv import SaveVolume

TOPIC = "/atracsys/drill_marker/measured_cp"
SERVICE = "/ambf/env/volumetric_drilling/save_volume"
CAMERA_INFO = "resources/ros2_test_assets/main_camera_info.yaml"
PIVOT = "TF marker_body-drill_tip"


def read_poses(path, rate):
    """Rows of (time, [x, y, z, rx, ry, rz, rw]). Without a t column, assume `rate` Hz."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    keys = ["x", "y", "z", "rx", "ry", "rz", "rw"]
    return [(float(r.get("t") or i / rate), [float(r[k]) for k in keys])
            for i, r in enumerate(rows)]


def local_launch(experiment, repo, out):
    """The experiment's launch.yaml with the recording machine's paths replaced."""
    text = (experiment / "config/launch.yaml").read_text()
    text = re.sub(r'"/[^"]*/volumetric_drilling_saint/', f'"{repo}/', text)
    text = re.sub(r'(config: )/.*/volumetric_drilling_saint/', rf'\g<1>{repo}/', text)
    text = re.sub(r'"/[^"]*/phantom/', f'"{experiment}/phantom/', text)
    path = out / "launch.yaml"
    path.write_text(text)
    return path


def save_volume(node, client, out_dir):
    req = SaveVolume.Request()
    req.output_dir = str(out_dir)
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=180)
    res = future.result()
    if res is None or not res.success:
        raise RuntimeError(f"save_volume failed: {res and res.message}")
    print(res.message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_file")
    ap.add_argument("out_dir")
    ap.add_argument("--experiment", required=True, help="folder holding config/ and phantom/")
    ap.add_argument("--saint-repo", default=str(Path.home() / "ros_ws/src/saint/volumetric_drilling_saint"))
    ap.add_argument("--pivot-offset-mm", type=float, nargs=3, default=[0, 0, 0],
                    metavar=("X", "Y", "Z"), help="added to the pivot calibration, marker frame")
    ap.add_argument("--rate", type=float, default=100.0, help="Hz, for CSVs without a t column")
    args = ap.parse_args()

    repo = Path(args.saint_repo)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    poses = read_poses(args.csv_file, args.rate)

    experiment = Path(args.experiment).resolve()
    cfg = yaml.safe_load((experiment / "config/tf_config_drill.yaml").read_text())
    pos = cfg[PIVOT]["transformation"]["position"]
    for axis, mm in zip("xyz", args.pivot_offset_mm):
        pos[axis] = float(pos[axis]) + mm / 1000.0
    tf_config = out / "tf_config.yaml"
    tf_config.write_text(yaml.safe_dump(cfg, sort_keys=False))

    launch = local_launch(experiment, repo, out)

    log = open(out / "ambf.log", "w")
    sim = subprocess.Popen(
        ["ambf_simulator", "--launch_file", str(launch), "-l", "6,10,14", "--mute", "true",
         "--nt", "1", "--tf_list", str(tf_config), "--cpf", str(repo / CAMERA_INFO),
         "--burr_diameter_mm", "3.6", "--voxel_removal_threshold", "60",
         "--physics_log", str(out / "physics_log.csv")],
        cwd=repo, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    rclpy.init()
    node = rclpy.create_node("replay_experiment")
    try:
        client = node.create_client(SaveVolume, SERVICE)
        pub = node.create_publisher(PoseStamped, TOPIC, 10)
        if not client.wait_for_service(timeout_sec=90):
            raise RuntimeError(f"Simulator did not come up, see {out / 'ambf.log'}")
        deadline = time.time() + 30
        while pub.get_subscription_count() == 0:
            if time.time() > deadline:
                raise RuntimeError("Nothing subscribed to the marker topic")
            time.sleep(0.2)
        time.sleep(3)  # let the scene settle
        save_volume(node, client, out / "before")

        start = time.monotonic()
        for t, p in poses:
            time.sleep(max(0.0, start + t - poses[0][0] - time.monotonic()))
            msg = PoseStamped()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "atracsys"
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = p[:3]
            o = msg.pose.orientation
            o.x, o.y, o.z, o.w = p[3:]
            pub.publish(msg)
        print(f"Replayed {len(poses)} poses in {time.monotonic() - start:.1f} s")
        time.sleep(3)
        save_volume(node, client, out / "after")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        os.killpg(sim.pid, signal.SIGINT)
        try:
            sim.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(sim.pid, signal.SIGKILL)
        log.close()


if __name__ == "__main__":
    main()
