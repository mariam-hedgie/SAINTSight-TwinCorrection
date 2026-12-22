#!/usr/bin/env python3
"""Find the drill tip in 3D (left rectified camera frame, mm) from one stereo frame.

Idea: the stone/box floor is the dominant plane. The drill, the hand and other tools
stand above it. Drop the green suction tool by colour, take the largest remaining
object (drill plus hand), and call the tip the object point farthest from the hand
(the part of the object that is high above the floor).

Input folder: left.png (rectified, full res) and disp.npy (half res), as written by
batch_stereo.py. Plain numpy/opencv, no GPU.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from stereo_depth import read_calib

SCALE = 0.5  # disparity map resolution relative to left.png


def xyz_map(calib, disp):
    h, w = disp.shape
    d = disp / SCALE
    z = calib["f"] * calib["baseline_mm"] / (d + calib["doffs"])
    u, v = np.meshgrid(np.arange(w) / SCALE, np.arange(h) / SCALE)
    x = (u - calib["cx"]) * z / calib["f"]
    y = (v - calib["cy"]) * z / calib["f"]
    P = np.stack([x, y, z], -1)
    P[~((disp > 0) & np.isfinite(z))] = np.nan
    return P


def fit_floor(P, rng, iters=200, tol=1.5):
    pts = P[::4, ::4].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    best = (0, None, None)
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = (np.abs((pts - s[0]) @ n) < tol).sum()
        if k > best[0]:
            best = (k, s[0], n)
    k, p0, n = best
    if n[2] > 0:  # make n point toward the camera (decreasing z)
        n = -n
    inl = pts[np.abs((pts - p0) @ n) < tol]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c)[2][2]
    if n[2] > 0:
        n = -n
    return c, n, k / len(pts)


def detect(folder, calib, min_height=6.0, hand_height=35.0, seed=0, exclude=None, min_area=2500):
    folder = Path(folder)
    disp = np.load(folder / "disp.npy")
    img = cv2.imread(str(folder / "left.png"))
    small = cv2.resize(img, (disp.shape[1], disp.shape[0]))
    P = xyz_map(calib, disp)
    c, n, floor_frac = fit_floor(P, np.random.default_rng(seed))
    height = np.where(np.isfinite(P[..., 0]), (P - c) @ n, np.nan)  # mm above the floor plane
    tool = np.nan_to_num(height, nan=0.0) > min_height
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = cv2.dilate(((hsv[..., 0] > 55) & (hsv[..., 0] < 100) & (hsv[..., 1] > 60)).astype(np.uint8), np.ones((9, 9)))
    tool &= green == 0
    if exclude is not None:
        tool &= ~exclude
    tool = cv2.morphologyEx(tool.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(tool)
    out = dict(ok=False, floor_frac=floor_frac, small=small, tool=tool)
    if n_cc < 2:
        return out
    h0 = np.nan_to_num(height, nan=0.0)
    # Hand and handle are the high part (far above the floor); the drill nose is the low
    # elongated part that leaves it. Take the largest low component as the nose.
    low = cv2.morphologyEx(((tool > 0) & (h0 < hand_height)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7)))
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(low)
    high = (tool > 0) & (h0 >= hand_height)
    if n_cc < 2 or high.sum() < 500:
        return out
    comp = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[comp, cv2.CC_STAT_AREA] < min_area:
        return out
    obj = lab == comp
    hc = np.nanmean(P[high], axis=0)
    ys, xs = np.nonzero(obj)
    pts = P[ys, xs]
    good = np.isfinite(pts).all(1)
    ys, xs, pts = ys[good], xs[good], pts[good]
    dist = np.linalg.norm(pts - hc, axis=1)
    k = int(np.argmax(dist))
    ty, tx = ys[k], xs[k]
    near = (np.hypot(ys - ty, xs - tx) < 3)
    tip = np.median(pts[near], axis=0)
    # drill direction in 3D: from the far half of the nose region toward the tip
    far = dist > np.percentile(dist, 60)
    base = pts[~far].mean(0)
    axis = tip - base
    axis /= np.linalg.norm(axis)
    out.update(ok=True, tip_mm=tip, axis=axis, tip_px=(tx / SCALE, ty / SCALE), obj=obj, hand_c=hc,
               tip_height=float(np.nanmedian(height[ys[near], xs[near]])), area=int(obj.sum()))
    return out


def overlay(res):
    im = res["small"].copy()
    m = res["obj"] if res["ok"] else res["tool"].astype(bool)
    im[m] = (0.6 * im[m] + 0.4 * np.array([0, 255, 255])).astype(np.uint8)
    if res["ok"]:
        tx, ty = (int(round(v * SCALE)) for v in res["tip_px"])
        cv2.circle(im, (tx, ty), 10, (0, 0, 255), 2)
        cv2.drawMarker(im, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames_dir", help="folder of t<seconds>/ frame folders")
    ap.add_argument("calib")
    ap.add_argument("out_npz")
    ap.add_argument("--overlay-dir")
    a = ap.parse_args()
    calib = read_calib(a.calib)
    dirs = [d for d in sorted(Path(a.frames_dir).glob("t*")) if (d / "disp.npy").exists()]
    # Fixed clutter (the dark fixture at the top right) shows up as "tool" in most frames.
    freq = sum(detect(d, calib)["tool"].astype(float) for d in dirs) / len(dirs)
    exclude = cv2.dilate((freq > 0.4).astype(np.uint8), np.ones((15, 15))).astype(bool)
    rows = []
    for d in dirs:
        r = detect(d, calib, exclude=exclude)
        t = float(d.name[1:])
        if a.overlay_dir:
            Path(a.overlay_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"{a.overlay_dir}/{d.name}.png", overlay(r))
        if r["ok"]:
            rows.append([t, *r["tip_mm"], *r["axis"], *r["tip_px"], r["tip_height"], r["area"], r["floor_frac"]])
        print(f"{d.name}: {'tip ' + str(np.round(r['tip_mm'], 1)) + ' h=%.1f' % r['tip_height'] if r['ok'] else 'no tip'}")
    np.savez(a.out_npz, rows=np.array(rows),
             cols=["t", "x", "y", "z", "ax", "ay", "az", "u", "v", "height", "area", "floor_frac"])


if __name__ == "__main__":
    main()
