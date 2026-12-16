#!/usr/bin/env python3
"""Characterize the PL10 dental phantom by shape, and split twin-vs-real error by route segment.

Usage: python3 characterize.py <.../P1/with-assistance> <out_dir>
Needs numpy, scipy, pynrrd, matplotlib.
"""
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nrrd
import numpy as np
from scipy import ndimage

VOX = 0.35  # mm
# Left-route centreline as (y, z) voxel waypoints, read off the left_allowed segment.
WAY = [(71, 103), (111, 103), (111, 120), (164, 120), (164, 71), (213, 71)]
NAMES = ["S1 straight", "T1 short jog", "S2 straight", "T2 cross leg", "S3 straight"]


def load(path):
    d, h = nrrd.read(path)
    out, i = {}, 0
    while f"Segment{i}_Name" in h:
        layer = d if d.ndim == 3 else d[int(h.get(f"Segment{i}_Layer", 0))]
        out[h[f"Segment{i}_Name"]] = layer == int(h[f"Segment{i}_LabelValue"])
        i += 1
    return out


def dice(a, b):
    return 2 * (a * b).sum() / (a.sum() + b.sum())


def best_shift(sim, real, region, reach=4):
    """Whole-voxel translation of sim that maximizes Dice with real inside region."""
    r = real & region
    best = max((dice(np.roll(sim, t, (0, 1, 2)) & region, r), -sum(map(abs, t)), t)
               for t in itertools.product(range(-reach, reach + 1), repeat=3))
    return np.array(best[2]), best[0]


def wall_normal_spread(mask, region):
    """Eigenvalues of mean(n n^T) over in-plane wall normals (y, z). Small minimum = slides freely."""
    soft = ndimage.gaussian_filter(mask.astype(np.float32), 1.0)
    g = np.stack([ndimage.sobel(soft, axis=a) for a in range(3)])
    edge = mask & ~ndimage.binary_erosion(mask) & region
    n = g[:, edge]
    n = n / (np.linalg.norm(n, axis=0) + 1e-9)
    wall = np.abs(n[0]) < 0.5  # drop floor and top faces
    return np.linalg.eigvalsh(np.cov(n[1:, wall], bias=True) + np.outer(*[n[1:, wall].mean(1)] * 2))


def segment_labels(shape):
    _, y, z = np.indices(shape)
    d = []
    for (y0, z0), (y1, z1) in zip(WAY[:-1], WAY[1:]):
        vy, vz = y1 - y0, z1 - z0
        t = np.clip(((y - y0) * vy + (z - z0) * vz) / (vy * vy + vz * vz), 0, 1)
        d.append(np.hypot(y - y0 - t * vy, z - z0 - t * vz))
    return np.argmin(d, axis=0)


def main():
    base, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    v = load(f"{base}/ambf_models/replay_burr3.6_thr60_vgl/PL10_D01_ambf_vs_gt.seg.nrrd")
    left = load(f"{base}/input_backup/PL10_D00_box_dental_left_path.seg.nrrd")

    # crop to the stone, with a margin so shifted voxels stay inside
    idx = np.argwhere(v["gt_stone"] | v["gt_drilled_stone"] | v["twin_drilled_stone"])
    box = tuple(slice(max(a - 8, 0), b + 9) for a, b in zip(idx.min(0), idx.max(0)))
    real, sim = v["gt_drilled_stone"][box], v["twin_drilled_stone"][box]
    stone = (v["gt_stone"] | v["gt_drilled_stone"])[box]
    allowed = left["left_allowed"][box]
    labels = segment_labels(v["gt_stone"].shape)[box]

    cols = ["region", "length_mm", "real_mm3", "sim_over_real", "stone_mm", "depth_mm",
            "outside_allowed_%", "normal_min", "normal_max",
            "shift_height_mm", "shift_y_mm", "shift_z_mm", "dice", "dice_shifted"]
    rows = []
    regions = [(n, labels == i) for i, n in enumerate(NAMES)] + [("whole route", np.ones_like(real))]
    for i, (name, reg) in enumerate(regions):
        reg = reg.astype(bool)
        r, s = real & reg, sim & reg
        foot = r.any(0)
        t, after = best_shift(sim, real, reg)
        lo, hi = wall_normal_spread(real, reg)
        length = (sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(WAY[:-1], WAY[1:]))
                  if name == "whole route" else
                  np.hypot(WAY[i + 1][0] - WAY[i][0], WAY[i + 1][1] - WAY[i][1])) * VOX
        rows.append([name, length, r.sum() * VOX**3, s.sum() / r.sum(),
                     np.median(stone.sum(0)[foot]) * VOX, np.median(r.sum(0)[foot]) * VOX,
                     100 * (r & ~allowed).sum() / r.sum(), lo, hi,
                     *(t * VOX), dice(sim & reg, r), after])

    with open(f"{out}/segments.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(row[0] + "," + ",".join(f"{x:.3f}" for x in row[1:]) + "\n")
    print(open(f"{out}/segments.csv").read())

    # Control: is there the same offset in material that nobody drilled?
    lines = ["structure,shift_height_mm,shift_y_mm,shift_z_mm,dice,dice_shifted"]
    for name, a, b in [("box", "twin_box", "gt_box"), ("undrilled stone", "twin_stone", "gt_stone")]:
        sm, rl = v[a][box], v[b][box]
        t, after = best_shift(sm, rl, np.ones_like(rl))
        lines.append(f"{name},{t[0] * VOX:.2f},{t[1] * VOX:.2f},{t[2] * VOX:.2f},{dice(sm, rl):.3f},{after:.3f}")
    with open(f"{out}/control.csv", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Shape alone: displace the real cavity by a known 1.05 mm and score it against itself.
    lines = ["region,dice_height,dice_y,dice_z"]
    for name, reg in regions:
        r = real & reg.astype(bool)
        scores = [dice(np.roll(real, 3, ax) & reg.astype(bool), r) for ax in range(3)]
        lines.append(name + "," + ",".join(f"{x:.3f}" for x in scores))
    with open(f"{out}/offset_test.csv", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 3, figsize=(13, 6))
    colours = np.where(real.any(0), labels[0], np.nan)
    ax[0].imshow(colours, cmap="tab10", vmin=0, vmax=9)
    for i, n in enumerate(NAMES):
        y, z = np.argwhere(colours == i).mean(0)
        ax[0].text(z, y, n.split()[0], ha="center", va="center", color="white", weight="bold")
    ax[0].set_title("Route segments")
    ax[1].imshow(real.sum(0) * VOX, cmap="viridis")
    ax[1].set_title("Real removed depth (mm)")
    im = ax[2].imshow((sim.sum(0).astype(float) - real.sum(0)) * VOX, cmap="RdBu_r", vmin=-4, vmax=4)
    ax[2].set_title("Sim minus real depth (mm)")
    plt.colorbar(im, ax=ax[2], shrink=0.8)
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(f"{out}/segments.png", dpi=110)


if __name__ == "__main__":
    main()
