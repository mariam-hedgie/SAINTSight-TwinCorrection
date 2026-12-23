#!/usr/bin/env python3
"""Rectify and run FoundationStereo on many frames of the microscope video.

Loads the model once. Per frame writes left.png (rectified, full res), disp.npy (half res)
into out_dir/t<seconds>/. Run with the fs_venv Python.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from stereo_depth import disparity, grab, load_model, read_calib, rectify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--stop", type=float, default=240.0)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--fs-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    calib = read_calib(a.calib)
    model = load_model(a.fs_dir, a.ckpt)
    for t in np.arange(a.start, a.stop, a.step):
        d = Path(a.out_dir) / f"t{t:07.2f}"
        if (d / "disp.npy").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        left, right = rectify(calib, *grab(a.video, t))
        cv2.imwrite(str(d / "left.png"), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
        np.save(d / "disp.npy", disparity(model, left, right, scale=a.scale).astype(np.float32))
    print("done")


if __name__ == "__main__":
    main()
