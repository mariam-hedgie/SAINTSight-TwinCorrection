#!/usr/bin/env python3
"""Does the drilled channel show up in the real stereo cloud?

For one frame folder (left.png + disp.npy from batch_stereo.py): fit the stone plane to
the stone-coloured pixels, compute height above/below it for every pixel, and write a
colour map plus numbers. Height < 0 is below the stone surface (cavity candidate).

Reports: plane fit residual on stone (the noise floor), and the height distribution
inside a user-given box (u0,v0,u1,v1 in full-res left.png pixels) around the channel.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from detect_tip import SCALE, xyz_map
from stereo_depth import read_calib


def stone_mask(small):
    """Cream/tan stone: warm hue, some saturation, not green, not dark.

    The plate gets paler and yellower across the field, so the limits are wide. Tighter ones
    (hue < 35, saturation > 40) cut off half of it on P1."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h > 8) & (h < 45) & (s > 20) & (v > 90)


def plate_mask(stone, shrink=9):
    """Stone plate outline: convex hull of the largest stone-coloured blob, shrunk a little.
    The channel is filled with pale powder, so the hull (not the colour mask) is the plate."""
    m = cv2.morphologyEx(stone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9)))  # specks on the tool widen the hull
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(stone.shape, bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnt, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea))
    out = np.zeros(stone.shape, np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return cv2.erode(out, np.ones((shrink, shrink))).astype(bool)


def fit_plane_robust(pts, rng, iters=300, tol=0.8):
    best = (0, None)
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = (np.abs((pts - s[0]) @ n) < tol).sum()
        if k > best[0]:
            best = (k, (s[0], n))
    p0, n = best[1]
    for _ in range(3):  # refine on inliers
        inl = pts[np.abs((pts - p0) @ n) < 2 * tol]
        p0 = inl.mean(0)
        n = np.linalg.svd(inl - p0, full_matrices=False)[2][2]
    if n[2] > 0:
        n = -n  # n points toward the camera, so height > 0 is above the surface
    return p0, n


def analyse(folder, calib, box=None, out=None, seed=0, ref=None):
    folder = Path(folder)
    disp = np.load(folder / "disp.npy")
    img = cv2.imread(str(folder / "left.png"))
    small = cv2.resize(img, (disp.shape[1], disp.shape[0]))
    P = xyz_map(calib, disp)
    ok = np.isfinite(P[..., 2])
    stone = stone_mask(small) & ok
    stone = cv2.erode(stone.astype(np.uint8), np.ones((5, 5))).astype(bool)
    rng = np.random.default_rng(seed)
    if ref is None:
        pts = P[stone]
        pts = pts[:: max(1, len(pts) // 40000)]
        p0, n = fit_plane_robust(pts, rng)
        plate = plate_mask(stone)
    else:
        # Static camera and phantom: take the plate outline and plane from a reference frame,
        # then refit the plane per frame on plate pixels near the reference plane (colour is
        # unreliable once the powder, glare and tools appear).
        plate = ref["plate"]
        dist = (P - ref["p0"]) @ ref["n"]
        sel = plate & ok & (np.abs(np.nan_to_num(dist, nan=99)) < 1.5)
        pts = P[sel]
        pts = pts[:: max(1, len(pts) // 40000)]
        p0, n = fit_plane_robust(pts, rng)
        stone = sel
    height = np.where(ok, (P - p0) @ n, np.nan)
    res = height[stone]
    res = res[np.abs(res) < 2.0]
    info = dict(n_stone=int(stone.sum()), plane_inliers_std=float(res.std()),
                plane_inliers_mean=float(res.mean()))
    # Channel = low region (below -2 mm) inside the stone area; flat stone = the rest.
    hz = np.nan_to_num(height, nan=0.0)
    low = (hz < -2.0) & (hz > -12.0) & plate
    low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(low)
    if n_cc > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ch = lab == k
        ring = cv2.dilate(ch.astype(np.uint8), np.ones((31, 31))).astype(bool) & ~cv2.dilate(ch.astype(np.uint8), np.ones((9, 9))).astype(bool)
        flat = stone & plate & ring & (np.abs(hz) < 1.5)
        fl = height[flat]
        mad = 1.4826 * np.median(np.abs(fl - np.median(fl))) if fl.size else float("nan")
        info.update(channel_px=int(ch.sum()), channel_area_mm2=float(ch.sum() / SCALE**2 * np.nanmedian(P[..., 2][ch]) ** 2 / calib["f"] ** 2),
                    channel_depth_median=float(-np.median(height[ch])), channel_depth_p90=float(-np.percentile(height[ch], 10)),
                    flat_noise_mad=float(mad), flat_n=int(flat.sum()))
    if box is not None:
        u0, v0, u1, v1 = [int(round(b * SCALE)) for b in box]
        hb = height[v0:v1, u0:u1]
        hb = hb[np.isfinite(hb)]
        info.update(box_n=int(hb.size), box_median=float(np.median(hb)),
                    box_p5=float(np.percentile(hb, 5)), box_p95=float(np.percentile(hb, 95)),
                    box_frac_below_2mm=float((hb < -2).mean()))
    if out is not None:
        vis = np.clip((height + 8) / 14, 0, 1)  # -8 mm .. +6 mm
        vis = cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[~ok] = 0
        pm = plate.astype(np.uint8)
        cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (255, 255, 255), 2)
        both = np.hstack([small, vis])
        if box is not None:
            cv2.rectangle(both, (u0, v0), (u1, v1), (255, 255, 255), 2)
        cv2.imwrite(str(out), both)
    info["_plane"] = (p0, n, plate)
    return info, height, stone


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--box", type=int, nargs=4, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ref", default=None, help="reference frame folder (clean stone) for plate outline and plane")
    a = ap.parse_args()
    calib = read_calib(a.calib)
    ref = None
    if a.ref:
        ri, _, _ = analyse(a.ref, calib)
        p0, n, plate = ri.pop("_plane")
        ref = dict(p0=p0, n=n, plate=plate)
    for f in a.folder:
        out = None
        if a.out_dir:
            Path(a.out_dir).mkdir(parents=True, exist_ok=True)
            out = Path(a.out_dir) / (Path(f).name + ".png")
        try:
            info, _, _ = analyse(f, calib, a.box, out, ref=ref)
        except ValueError:  # no usable plate pixels (tool or glare over the stone)
            print(Path(f).name, "skipped: no usable plate pixels")
            continue
        info.pop("_plane")
        print(Path(f).name, {k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()})
