#!/usr/bin/env python3
"""Channel depth in the post-drill CT, by two definitions.

  thickness  removed stone in each column (what segments.csv reports)
  as stereo  remaining surface below a plane fitted to the stone, where more than 2 mm down
             (what correction_loop/real_cavity.py measures)

Usage: python3 channel_depth.py <.../P1/with-assistance>
Needs numpy, scipy, pynrrd.
"""
import sys

import numpy as np
from scipy import ndimage

from characterize import VOX, load


def main():
    v = load(f"{sys.argv[1]}/ambf_models/replay_burr3.6_thr60_vgl/PL10_D01_ambf_vs_gt.seg.nrrd")
    idx = np.argwhere(v["gt_stone"] | v["gt_drilled_stone"])
    box = tuple(slice(max(a - 8, 0), b + 9) for a, b in zip(idx.min(0), idx.max(0)))
    # Axis 0 is height, with the box floor at low indices. Flip so that index 0 is the top.
    left, gone = v["gt_stone"][box][::-1], v["gt_drilled_stone"][box][::-1]
    stone = left | gone

    has, foot = stone.any(0), gone.any(0)
    thick = gone.sum(0) * VOX
    top_pre = np.argmax(stone, 0) * VOX                                 # larger is deeper
    floor = (stone.shape[0] - np.argmax(stone[::-1], 0)) * VOX          # box floor under the stone
    top_post = np.where(left.any(0), np.argmax(left, 0) * VOX, floor)   # channel cut right through

    inner = ndimage.binary_erosion(has, iterations=4)
    flat = inner & ~ndimage.binary_dilation(foot, iterations=3)
    yy, zz = np.indices(flat.shape)
    A = np.c_[yy[flat], zz[flat], np.ones(flat.sum())]
    use = np.ones(len(A), bool)
    for _ in range(10):
        c = np.linalg.lstsq(A[use], top_pre[flat][use], rcond=None)[0]
        use = np.abs(A @ c - top_pre[flat]) < 0.8
    below = top_post - (c[0] * yy + c[1] * zz + c[2])

    low = ndimage.binary_opening(inner & (below > 2) & (below < 12))
    lab, n = ndimage.label(low)
    channel = lab == 1 + np.argmax(ndimage.sum(low, lab, range(1, n + 1)))
    print(f"thickness, median over cut columns:  {np.median(thick[foot]):.2f} mm")
    print(f"as stereo, median / p90:             {np.median(below[channel]):.2f} / "
          f"{np.percentile(below[channel], 90):.2f} mm over {channel.sum() * VOX**2:.0f} mm2")


if __name__ == "__main__":
    main()
