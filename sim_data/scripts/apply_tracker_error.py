#!/usr/bin/env python3
"""Run B input: true marker poses -> poses as the tracker-only twin would see them.

  python3 sim_data/scripts/apply_tracker_error.py runs/<id>/motion_true.csv runs/<id>/motion_tracker.csv --seed 0

The error model is in your_parts/tracker_error.py (Mariam's part).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim.poses_csv import read_poses, write_poses, PERIOD_S  # noqa: E402
from your_parts.tracker_error import perturb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("true_csv", type=Path)
ap.add_argument("out_csv", type=Path)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

poses = read_poses(a.true_csv)
t = np.arange(len(poses)) * PERIOD_S
out = perturb(t, poses, np.random.default_rng(a.seed))
assert out.shape == poses.shape, "perturb must return (N, 7) poses"
write_poses(a.out_csv, out)
print(f"wrote {a.out_csv}")
