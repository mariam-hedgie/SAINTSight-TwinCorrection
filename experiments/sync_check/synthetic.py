#!/usr/bin/env python3
"""Synthetic tracker and camera records of one back-and-forth tool motion, and the error table.

  python3 synthetic.py       # writes results/synthetic.csv
"""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sync

OFFSETS_MS = (40.0, -40.0, 51.7, -80.0, 0.0, 250.0, -250.0)
MOTIONS = {"varying 0.3-1 Hz": None, "steady 0.3 Hz": 0.3, "steady 0.6 Hz": 0.6, "steady 1 Hz": 1.0}
DURATION, PAUSE = 30.0, 3.0


def motion(t, hz, rng_phase):
    """Displacement in mm along one axis: still until PAUSE, then back and forth."""
    u = np.clip(t - PAUSE, 0, None)
    if hz is None:                      # frequency wanders between 0.3 and 1 Hz
        # phase = integral of 2 pi f(u), f = 0.65 + 0.35 sin(2 pi u / 11 + p)
        phase = 2 * np.pi * (0.65 * u - 0.35 * 11 / (2 * np.pi)
                             * (np.cos(2 * np.pi * u / 11 + rng_phase) - np.cos(rng_phase)))
    else:
        phase = 2 * np.pi * hz * u
    return 15.0 * np.sin(phase)


def records(offset_s, hz=None, seed=0, noise_tracker=0.1, noise_camera=0.5, drop=0.05, gap=1.0):
    """(t_tracker, xyz_tracker, t_camera, xyz_camera); camera clock = tracker clock + offset_s."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi)
    axis = np.array([0.8, 0.5, 0.33])
    axis /= np.linalg.norm(axis)

    def stamps(rate):
        n = int(DURATION * rate)
        return np.sort(np.arange(n) / rate + rng.uniform(-0.3, 0.3, n) / rate)

    t_a = stamps(300.0)
    start = rng.uniform(PAUSE + 2, DURATION - 5)
    t_a = t_a[(t_a < start) | (t_a > start + gap)]                  # one tracker dropout
    t_true = stamps(30.0)
    t_true = t_true[rng.random(len(t_true)) > drop]                 # dropped frames
    a = motion(t_a, hz, phase)[:, None] * axis + rng.normal(0, noise_tracker, (len(t_a), 3))
    b = motion(t_true, hz, phase)[:, None] * axis
    b = b @ Rotation.random(random_state=rng).as_matrix().T + rng.normal(0, noise_camera, (len(t_true), 3))
    return t_a, a, t_true + offset_s, b


def errors(hz, offset_ms, seeds=range(20)):
    out = {"correlation": [], "peaks": []}
    for seed in seeds:
        data = records(offset_ms / 1000, hz, seed)
        out["correlation"].append(1000 * sync.correlate(*data)[0] - offset_ms)
        out["peaks"].append(1000 * sync.match_peaks(*data)[0] - offset_ms)
    return {k: np.abs(v) for k, v in out.items()}


def main():
    rows = []
    for name, hz in MOTIONS.items():
        for offset in OFFSETS_MS:
            for method, e in errors(hz, offset).items():
                rows.append(dict(motion=name, offset_ms=offset, method=method, trials=len(e),
                                 median_abs_error_ms=round(float(np.median(e)), 2),
                                 max_abs_error_ms=round(float(e.max()), 2),
                                 failures_over_8ms=int((~(e <= 8)).sum())))
                print(rows[-1])
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    with open(out / "synthetic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
