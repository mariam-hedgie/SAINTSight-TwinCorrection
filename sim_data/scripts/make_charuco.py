#!/usr/bin/env python3
"""Build the virtual ChArUco board (texture, OBJ, ADF) and a calibration pose sequence.

python3 sim_data/scripts/make_charuco.py --out-dir ../data/board --cpf $SAINT_DIR/resources/ros2_test_assets/main_camera_info.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim import charuco
from saintsim.paths import PHANTOM, external

ap = argparse.ArgumentParser()
ap.add_argument("--board", type=Path, default=HERE / "config/charuco.yaml")
ap.add_argument("--rig", type=Path, default=HERE / "config/rig.yaml")
ap.add_argument("--cpf", type=Path, required=True, help="AMBF camera file passed to --cpf")
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--phantom", type=Path, default=PHANTOM / "phantom01.yaml")
a = ap.parse_args()
board = yaml.safe_load(a.board.read_text())
out = external(a.out_dir)
out.mkdir(parents=True, exist_ok=False)
charuco.calibration_view(a.cpf, out / "camera.yaml", board["calib_sequence"]["rig_lift_m"])
charuco.build_board(out, out / "camera.yaml", a.phantom, yaml.safe_load(a.rig.read_text()), board)
