#!/usr/bin/env python3
"""Check the tip-based camera pose against the stereo cloud, with no tip detection.

The last frames show the whole channel with an unoccluded floor. While the drill cuts, the
tracked tip sits on that floor. So for every tracker sample (video time 100 s to the end),
project the tracked tip into the final frame with the fitted pose, read the floor height
there (mm above the stone plane, from real_cavity.py), and compare it with the tip's own
height above the same plane. The difference is a vertical pose error plus the depth error
of the stereo floor; its spread says how well the pose places the tip across the plate.

Run: python floor_check.py FRAME_DIR REF_DIR TIPS_NPZ POSE_JSON --calib CALIB
"""
import argparse
import json
from pathlib import Path

import numpy as np

from real_cavity import analyse
from stereo_depth import read_calib
from detect_tip import SCALE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("ref")
    ap.add_argument("tips_npz")
    ap.add_argument("pose_json")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--t-min", type=float, default=116.0)
    ap.add_argument("--t-max", type=float, default=225.0)
    ap.add_argument("--tip-lift", type=float, default=0.0, help="mm to add to the tracked tip along the plane normal")
    a = ap.parse_args()

    calib = read_calib(a.calib)
    ri, _, _ = analyse(a.ref, calib)
    p0r, nr, plate = ri.pop("_plane")
    info, height, _ = analyse(a.frame, calib, ref=dict(p0=p0r, n=nr, plate=plate))
    p0, n, _ = info.pop("_plane")
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()})

    pose = json.load(open(a.pose_json))
    R = np.array(pose["R_world_to_cam"])
    t = np.array(pose["t_mm"])
    off = pose["video_to_bag_offset_s"]
    trk = np.load(a.tips_npz)
    tt, tip = trk["t"], trk["tip"] * 1000.0

    floor = np.nan_to_num(height, nan=0.0) < -2.0
    rows = []
    for tv in np.arange(a.t_min, a.t_max, 0.5):
        tb = tv + off
        if not (tt[0] < tb < tt[-1]):
            continue
        w = np.array([np.interp(tb, tt, tip[:, k]) for k in range(3)])
        pc = R @ w + t
        u = (calib["f"] * pc[0] / pc[2] + calib["cx"]) * SCALE
        v = (calib["f"] * pc[1] / pc[2] + calib["cy"]) * SCALE
        iu, iv = int(round(u)), int(round(v))
        if not (3 <= iu < height.shape[1] - 3 and 3 <= iv < height.shape[0] - 3):
            continue
        if not floor[iv - 2:iv + 3, iu - 2:iu + 3].all():
            continue  # tip not over the final channel (approach, repositioning)
        h_floor = float(np.nanmedian(height[iv - 2:iv + 3, iu - 2:iu + 3]))
        h_tip = float((pc - p0) @ n) + a.tip_lift
        rows.append((tv, iu / SCALE, iv / SCALE, h_tip, h_floor))
    r = np.array(rows)
    if len(r) == 0:
        print("no tracker samples fall over the channel")
        return
    d = r[:, 3] - r[:, 4]
    print(f"{len(r)} samples over the channel (0.5 s steps), video {r[0,0]:.0f} to {r[-1,0]:.0f} s")
    print(f"tracked tip height above stone plane: median {np.median(r[:,3]):.2f} mm, p10 {np.percentile(r[:,3],10):.2f}, p90 {np.percentile(r[:,3],90):.2f}")
    print(f"stereo floor height at the tip pixel:  median {np.median(r[:,4]):.2f} mm, p10 {np.percentile(r[:,4],10):.2f}, p90 {np.percentile(r[:,4],90):.2f}")
    print(f"tip minus floor: median {np.median(d):.2f} mm, mean {d.mean():.2f}, std {d.std():.2f}, p10 {np.percentile(d,10):.2f}, p90 {np.percentile(d,90):.2f}")
    print(f"lower envelope of tip minus floor (the tip cannot cut below the final floor): min {d.min():.2f}, p2 {np.percentile(d,2):.2f}, p5 {np.percentile(d,5):.2f} mm")
    np.savetxt(Path(a.frame).parent / "floor_check.csv", r, delimiter=",", header="t_video,u,v,h_tip,h_floor", fmt="%.3f")


if __name__ == "__main__":
    main()
