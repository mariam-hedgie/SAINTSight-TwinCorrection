#!/usr/bin/env python3
"""Write a scripted drill path as a marker-pose CSV (same format as recorded motions).

  python3 sim_data/scripts/make_motion.py spiral --entry 0.01 0.02 -0.03 --axis 0 0 -1 \
      --tf-config $SAINT_DIR/resources/ros2_test_assets/phantom01/motions/tf_config.yaml \
      --out ../data/sim/motions/spiral_r2mm.csv

Entry points: take one from a recorded CSV where the tip touches the surface
(e.g. atracsys_touching_surface.csv) so the path starts on the phantom.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim import motion
from saintsim.paths import external
from saintsim.poses_csv import write_poses

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["line", "spiral", "sinusoid"])
ap.add_argument("--entry", type=float, nargs=3, required=True, help="tip start (m, world)")
ap.add_argument(
    "--axis", type=float, nargs=3, default=[0, 0, -1], help="drilling / motion direction"
)
ap.add_argument(
    "--tip-quat", type=float, nargs=4, default=[0, 0, 0, 1], help="fixed tip orientation xyzw"
)
ap.add_argument(
    "--tf-config", type=Path, required=True, help="tf_config.yaml with the marker->tip entry"
)
ap.add_argument("--tf-entry", default="TF marker_body-drill_tip")
ap.add_argument("--depth", type=float, default=0.003)
ap.add_argument("--speed", type=float, default=0.002, help="m/s")
ap.add_argument("--radius", type=float, default=0.002)
ap.add_argument("--pitch", type=float, default=0.0005)
ap.add_argument("--turns", type=float, default=5)
ap.add_argument("--amplitude", type=float, default=0.005)
ap.add_argument("--freq", type=float, default=0.2, help="Hz, keep slow for the sync check")
ap.add_argument("--duration", type=float, default=20.0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

if a.kind == "line":
    tip = motion.line_plunge(a.entry, a.axis, a.depth, a.speed)
elif a.kind == "spiral":
    tip = motion.spiral(a.entry, a.axis, a.radius, a.pitch, a.turns, a.speed)
else:
    tip = motion.sinusoid(a.entry, a.axis, a.amplitude, a.freq, a.duration)

tf = yaml.safe_load(a.tf_config.read_text())[a.tf_entry]["transformation"]
marker_T_tip = motion.transform_from_tf_entry(tf["position"], tf["orientation"])
write_poses(
    external(a.out), motion.tip_path_to_marker_poses(tip, np.array(a.tip_quat), marker_T_tip)
)
print(f"{a.kind}: {len(tip)} poses ({len(tip) * 0.01:.1f} s) -> {a.out}")
