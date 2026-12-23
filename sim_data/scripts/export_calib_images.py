#!/usr/bin/env python3
"""Calibration bag -> left_XXXX.png / right_XXXX.png pairs (same naming as C2/data).

Takes one stereo pair per held board pose: the pair closest in time to the middle of
each hold, so the board is still. Pairs are matched by header stamp (tolerance --tol).

  python3 sim_data/scripts/export_calib_images.py <calib_dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim.bag import read_messages, stamp_s, image_to_numpy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("calib_dir", type=Path)
ap.add_argument("--tol", type=float, default=0.005, help="max left/right stamp gap, s")
a = ap.parse_args()
import cv2  # noqa: E402

t = yaml.safe_load((HERE / "config/topics.yaml").read_text())
L, R, B = t["images"]["left"], t["images"]["right"], t["board_pose"]
lefts, rights, board_changes, last = {}, {}, [], None
for topic, msg, _ in read_messages(a.calib_dir / "bag", [L, R, B]):
    if topic == B:
        key = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        if key != last:
            board_changes.append(stamp_s(msg)); last = key
    else:
        (lefts if topic == L else rights)[stamp_s(msg)] = msg

if len(board_changes) < 2:
    sys.exit("Board pose never changed in the bag; check the board topic.")
r_stamps = np.array(sorted(rights))
out = a.calib_dir / "images"
out.mkdir(exist_ok=True)
n = 0
ends = board_changes[1:] + [board_changes[-1] + (board_changes[-1] - board_changes[-2])]
for start, end in zip(board_changes, ends):
    mid = 0.5 * (start + end)
    cands = [s for s in lefts if start < s < end]
    if not cands:
        continue
    sl = min(cands, key=lambda s: abs(s - mid))
    sr = r_stamps[np.argmin(np.abs(r_stamps - sl))]
    if abs(sr - sl) > a.tol:
        continue
    cv2.imwrite(str(out / f"left_{n:04d}.png"), image_to_numpy(lefts[sl]))
    cv2.imwrite(str(out / f"right_{n:04d}.png"), image_to_numpy(rights[sr]))
    n += 1
print(f"{n} stereo pairs -> {out} (of {len(board_changes)} board poses)")
