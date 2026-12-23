#!/usr/bin/env python3
"""Did the microscope move during the recording? Floor plane and image shift per frame.

Reads the frame folders of batch_stereo.py. If the camera were fixed relative to the
phantom, the floor plane (distance and normal in the camera frame) and the phantom's
position in the image would not change. Prints a table.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from detect_tip import fit_floor, xyz_map
from stereo_depth import read_calib


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames_dir")
    ap.add_argument("calib")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    calib = read_calib(a.calib)
    dirs = sorted(Path(a.frames_dir).glob("t*"))[:: a.every]
    ref = None
    print("   t(s)  floor dist(mm)  normal tilt(deg)  image shift vs first (px, full res)  floor inliers")
    for d in dirs:
        disp = np.load(d / "disp.npy")
        c, n, frac = fit_floor(xyz_map(calib, disp), np.random.default_rng(0))
        dist = float(abs(c @ n))
        tilt = float(np.degrees(np.arccos(abs(n[2]))))
        g = cv2.cvtColor(cv2.resize(cv2.imread(str(d / "left.png")), (disp.shape[1], disp.shape[0])), cv2.COLOR_BGR2GRAY)
        g = np.float32(g[40:500, 40:600])  # left part: stone and box, away from the drill and the fixture
        win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if ref is None:
            ref = g
        (dx, dy), resp = cv2.phaseCorrelate(ref, g, win)
        print(f"{float(d.name[1:]):7.0f} {dist:12.1f} {tilt:14.1f} {2 * dx:12.1f} {2 * dy:8.1f}   {frac:.2f}  (corr {resp:.2f})")


if __name__ == "__main__":
    main()
