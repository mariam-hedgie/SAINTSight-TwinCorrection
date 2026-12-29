import numpy as np

import render as R
from compare import score


def test_ground_truth_disparity_links_the_two_views():
    left, right, gt = R.pair(4.0, "y", noise=0.0)
    d = R.F * R.BASE / gt["z"] - R.DOFFS
    u = np.arange(R.W)[None] - d                     # where each left pixel appears on the right
    v = np.broadcast_to(np.arange(R.H)[:, None], u.shape)
    u0 = np.clip(np.floor(u).astype(int), 0, R.W - 2)
    w = u - u0
    img = right[..., 0].astype(float)
    warped = (1 - w) * img[v, u0] + w * img[v, u0 + 1]
    seen = (u >= 0) & (u < R.W - 1)
    diff = np.abs(warped - left[..., 0])[seen]
    assert np.median(diff) < 4                       # grey levels; unrelated pixels differ by ~30


def test_perfect_disparity_scores_the_true_depth():
    _, _, gt = R.pair(6.5, "x")
    s = score(R.F * R.BASE / gt["z"] - R.DOFFS, gt)
    assert s["plate_abs_mm"] < 1e-6 and s["floor_abs_mm"] < 1e-6
    assert abs(s["channel_depth_mm"] - 6.5) < 0.02
