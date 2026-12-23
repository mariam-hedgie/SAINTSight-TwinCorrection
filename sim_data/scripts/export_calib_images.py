#!/usr/bin/env python3
"""Export the closest stereo pair to each board hold midpoint with bounded RAM."""

import argparse
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.bag import image_to_numpy, read_messages, stamp_s, stereo_pairs
from saintsim.paths import external


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("calib_dir", type=external)
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    folder = a.calib_dir
    topics = yaml.safe_load((folder / "topics.yaml").read_text())
    hold = yaml.safe_load((folder / "charuco.yaml").read_text())["calib_sequence"]["hold_s"]
    bag = folder / "bag"
    starts = []
    last = None
    for _, msg, _ in read_messages(bag, [topics["board_pose"]]):
        if msg.pose != last:
            starts.append(stamp_s(msg))
            last = msg.pose
    if len(starts) < 2:
        sys.exit("Board pose never changed")
    out = external(folder / "images")
    out.mkdir(exist_ok=False)
    pairs = iter(stereo_pairs(read_messages(bag, list(topics["images"].values())), topics, a.tol))
    current = next(pairs, None)
    n = 0
    for start, end in zip(starts, starts[1:] + [starts[-1] + hold]):
        best = None
        while current and min(current[:2]) < end:
            tl, tr, lm, rm = current
            if start < min(tl, tr) and max(tl, tr) < end:
                diff = abs(tl - (start + end) / 2)
                if best is None or diff < best[0]:
                    best = diff, lm, rm
            current = next(pairs, None)
        if best:
            for side, msg in zip(("left", "right"), best[1:]):
                if not cv2.imwrite(str(out / f"{side}_{n:04d}.png"), image_to_numpy(msg)):
                    raise OSError("Image write failed")
            n += 1
    print(f"Exported {n}/{len(starts)} holds into {out}")
    if not n:
        sys.exit("No matching pairs")


if __name__ == "__main__":
    main()
