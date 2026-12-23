#!/usr/bin/env python3
"""Build the virtual ChArUco board (texture, OBJ, ADF) and a calibration pose sequence.

  python3 sim_data/scripts/make_charuco.py --cpf $SAINT_DIR/resources/ros2_test_assets/main_camera_info.yaml
"""
import argparse
import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim import charuco  # noqa: E402
from saintsim.poses_csv import write_poses  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--board", type=Path, default=HERE / "config/charuco.yaml")
ap.add_argument("--rig", type=Path, default=HERE / "config/rig.yaml")
ap.add_argument("--cpf", type=Path, required=True, help="AMBF camera file passed to --cpf")
ap.add_argument("--out-dir", type=Path, default=HERE / "adf/charuco")
ap.add_argument("--poses-out", type=Path, default=HERE / "adf/charuco/calib_poses.csv")
a = ap.parse_args()

cfg = yaml.safe_load(a.board.read_text())
rig = yaml.safe_load(a.rig.read_text())
a.out_dir.mkdir(parents=True, exist_ok=True)
w, h = charuco.make_texture(cfg, a.out_dir / "charuco_board.png")
charuco.write_plane_obj(w, h, "charuco_board.png", a.out_dir / "charuco_board.obj")
adf = charuco.board_adf(str(a.out_dir.resolve()) + "/", "charuco_board.obj")
(a.out_dir / "charuco_board.yaml").write_text("# AMBF Version: (0.1)\n" + yaml.safe_dump(adf, sort_keys=False))

seq = dict(cfg["calib_sequence"])
p, fwd, up, look_dist = charuco.camera_pose_from_cpf(a.cpf)
if seq.get("working_distance_m") is None:
    seq["working_distance_m"] = look_dist
f = rig["intrinsics"]["fy_px"]
field_h = seq["working_distance_m"] * rig["image"]["height"] / f
field_w = seq["working_distance_m"] * rig["image"]["width"] / f
if h < 0.2 * field_h or w > field_w:
    print("note: board covers little (or more than all) of the view; check rig.yaml and charuco.yaml")
poses = charuco.calib_poses(p, fwd, up, seq, field_w, field_h)
write_poses(a.poses_out, poses)
print(f"board {w*1000:.1f} x {h*1000:.1f} mm, field {field_w*1000:.0f} x {field_h*1000:.0f} mm at "
      f"{seq['working_distance_m']:.3f} m, {len(poses)} poses -> {a.poses_out}")
