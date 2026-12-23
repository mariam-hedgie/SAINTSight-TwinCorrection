#!/usr/bin/env python3
"""Find when the microscope view moves: frame-to-frame change of the left image's stone/box area.

Prints the times where the view is moving (large change at 0.1 s spacing) and writes
segments.json with the still stretches before and after. Drill and hand sit on the right,
so only the left 60% of the image is compared. Uses OpenCV only.
"""
import argparse
import json

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--stop", type=float, default=90.0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--thresh", type=float, default=3.0, help="mean abs grey difference counted as moving")
    ap.add_argument("--out", default="segments.json")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ts = np.arange(a.start, a.stop, a.step)
    prev, diffs = None, []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        g = cv2.cvtColor(cv2.resize(f[:, : f.shape[1] // 2 * 6 // 10], (320, 270)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (5, 5), 0)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    diffs = np.array(diffs)
    moving = ts[diffs > a.thresh]
    for t, d in zip(ts, diffs):
        if d > 1.0:
            print(f"{t:6.1f} s  diff {d:5.1f}{'  <- moving' if d > a.thresh else ''}")
    if len(moving) == 0:
        raise SystemExit("No movement found; lower --thresh")
    seg = dict(before_end_s=float(moving[0] - a.step), after_start_s=float(moving[-1] + a.step), fps=fps)
    print(seg)
    json.dump(seg, open(a.out, "w"))


if __name__ == "__main__":
    main()
