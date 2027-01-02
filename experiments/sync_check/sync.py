"""Time offset between tracker and camera from one tool motion seen by both.

Both functions take timestamps (s) and positions (N, or N x 3, any units and frames) and
return the offset as camera time minus tracker time: camera_t = tracker_t + offset.
Each signal is reduced to its main direction of motion, so the two frames need not be aligned
and the sign may be flipped.
"""
import warnings

import numpy as np
from scipy.signal import find_peaks


def main_axis(x):
    """Positions projected on their direction of largest motion (sign arbitrary)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        return x - x.mean()
    x = x - x.mean(0)
    return x @ np.linalg.svd(x, full_matrices=False)[2][0]


def on_grid(grid, t, s, max_gap):
    """Linear interpolation onto `grid`; NaN outside the data and inside gaps."""
    out = np.interp(grid, t, s, left=np.nan, right=np.nan)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    out[t[i] - t[i - 1] > max_gap] = np.nan
    return out


def lag_scores(t_tracker, x_tracker, t_camera, x_camera, lags, dt, max_gap):
    """Correlation at each lag, and the share of tracker samples that had a camera sample."""
    a, b = main_axis(x_tracker), main_axis(x_camera)
    grid = np.arange(t_tracker[0], t_tracker[-1], dt)
    ref = on_grid(grid, t_tracker, a, max_gap)
    r, overlap = np.zeros(len(lags)), np.zeros(len(lags))
    for k, lag in enumerate(lags):
        other = on_grid(grid + lag, t_camera, b, max_gap)
        ok = np.isfinite(ref) & np.isfinite(other)
        overlap[k] = ok.sum() / max(np.isfinite(ref).sum(), 1)
        if ok.sum() < 2:
            continue
        u, v = ref[ok] - ref[ok].mean(), other[ok] - other[ok].mean()
        r[k] = u @ v / max(np.sqrt((u @ u) * (v @ v)), 1e-12)
    return r, overlap


def check_range(t_tracker, x_tracker, t_camera, x_camera, search=0.5, wide=10.0, max_gap=0.15):
    """Warn if the offset may be outside +-search, where the estimate would be wrong.

    Looks over +-wide s for a lag that fits clearly better than any inside +-search, and also
    warns if nothing inside fits well, which covers clocks further apart than `wide`.
    """
    lags = np.arange(-wide, wide + 0.005, 0.01)
    r, overlap = lag_scores(t_tracker, x_tracker, t_camera, x_camera, lags, 0.01, max_gap)
    r = np.where(overlap >= 0.5, np.abs(r), 0.0)
    inside = r[np.abs(lags) <= search + 1e-9].max()
    k = int(np.argmax(r))
    if abs(lags[k]) > search and r[k] > inside + 0.008:
        warnings.warn(f"tracker and camera clocks look {lags[k]:+.2f} s apart, outside the "
                      f"+-{search} s search: the offset is wrong. Align the clocks first.")
    elif inside < 0.9:
        warnings.warn(f"best correlation within +-{search} s is only {inside:.2f}: the clocks "
                      f"may differ by more than that, so do not trust the offset.")


def correlate(t_tracker, x_tracker, t_camera, x_camera, search=0.5, dt=0.002, max_gap=0.15):
    """Offset at the largest absolute correlation within +-search, refined by a parabola.

    Returns (offset_s, correlation). A negative correlation means the signs are flipped.
    Samples in a gap of either signal are left out at every lag.
    """
    check_range(t_tracker, x_tracker, t_camera, x_camera, search, max_gap=max_gap)
    lags = np.arange(-search - dt, search + 1.5 * dt, dt)
    r, _ = lag_scores(t_tracker, x_tracker, t_camera, x_camera, lags, dt, max_gap)
    k = 1 + int(np.argmax(np.abs(r[1:-1])))
    y0, y1, y2 = np.abs(r[k - 1:k + 2])
    curve = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / curve if curve < 0 else 0.0
    return float(lags[k] + shift * dt), float(r[k])


def turning_points(t, s, half_window=0.35, max_gap=0.15):
    """Times of the motion's reversals: (times, +1 for a maximum or -1 for a minimum)."""
    dt = 0.01
    grid = np.arange(t[0], t[-1], dt)
    g = on_grid(grid, t, s, max_gap)
    g = np.where(np.isfinite(g), g, 0.0)
    kernel = np.ones(9) / 9
    g = np.convolve(g, kernel, mode="same")
    prominence = 0.5 * np.subtract(*np.percentile(s, [95, 5]))
    times, kinds = [], []
    for kind in (1, -1):
        for i in find_peaks(kind * g, prominence=prominence, distance=int(0.3 / dt))[0]:
            near = np.abs(t - grid[i]) <= half_window
            if near.sum() < 5:
                continue
            u = t[near] - grid[i]
            if np.diff(t[near]).max() > max_gap:
                continue
            c2, c1, _ = np.polyfit(u, s[near], 2)
            if c2 * kind >= 0 or abs(c1 / (2 * c2)) > half_window:
                continue
            times.append(grid[i] - c1 / (2 * c2))
            kinds.append(kind)
    order = np.argsort(times)
    return np.array(times)[order], np.array(kinds)[order]


def match_peaks(t_tracker, x_tracker, t_camera, x_camera, search=0.5):
    """Median camera-minus-tracker time over matched reversals.

    Returns (offset_s, pairs, sign). Both signs are tried; the one that matches more
    reversals, then with the smaller spread, wins.
    """
    check_range(t_tracker, x_tracker, t_camera, x_camera, search)
    ta, ka = turning_points(t_tracker, main_axis(x_tracker))
    best = None
    for sign in (1, -1):
        tb, kb = turning_points(t_camera, sign * main_axis(x_camera))
        diff = []
        for t, k in zip(ta, ka):
            d = tb[kb == k] - t
            d = d[np.abs(d) <= search]
            if d.size:
                diff.append(d[np.argmin(np.abs(d))])
        if not diff:
            continue
        spread = float(np.median(np.abs(diff - np.median(diff))))
        key = (len(diff) // 3, -spread)
        if best is None or key > best[0]:
            best = (key, float(np.median(diff)), len(diff), sign)
    if best is None:
        return float("nan"), 0, 0
    return best[1:]


def estimate_offset(t_tracker, x_tracker, t_camera, x_camera, search=0.5, agree=0.02):
    """The offset to use: correlation's, checked against peak matching.

    Returns (offset_s, agreed). Warns, with agreed False, if peak matching finds no offset or
    one more than `agree` s away.
    """
    data = (t_tracker, x_tracker, t_camera, x_camera)
    offset = correlate(*data, search=search)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # correlate has already checked the range
        peaks = match_peaks(*data, search=search)[0]
    agreed = bool(abs(peaks - offset) <= agree)     # False for NaN
    if not agreed:
        warnings.warn(f"correlation gives {offset:+.3f} s and peak matching {peaks:+.3f} s: "
                      "check the recording before using the offset.")
    return offset, agreed
