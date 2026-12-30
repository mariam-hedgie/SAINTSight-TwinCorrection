#!/usr/bin/env python3
"""Synthetic test of the nine-parameter fit: 20 trials per cut depth, then stress cases.

Data come from the estimator's own shape model (analytic phantom, swept burr, perfect labels),
so this checks the estimator, not the simulator or stereo. Run:  python synthetic.py
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fit import BURR_RADIUS, SIMULATED_CUT_RADIUS, Drill, fit, swept_distance

HALF = np.array([30.0, 20.0])
CENTRE = np.array([0.0, 0.0, 5.0])
WAYPOINTS = np.array([[-18, -6], [-6, 6], [6, -6], [18, 6]], float)  # zigzag, like the P1 channel
P_TRUE = np.array([0.0, 0.0, 120.0])                                 # burr centre in D
DEPTHS = (0.5, 1.5, 3.0)


class Phantom:
    """A block of stone with a domed, gently bumpy top (flat=True removes both)."""

    def __init__(self, flat=False):
        self.flat = flat

    def height(self, x, y):
        if self.flat:
            return np.full(np.shape(x), 10.0)
        return 10 - 0.004 * x**2 - 0.008 * y**2 + 0.6 * np.sin(x / 5) * np.cos(y / 4)

    def value(self, q):
        x, y, z = q.T
        e = 1e-4
        hx = (self.height(x + e, y) - self.height(x - e, y)) / (2 * e)
        hy = (self.height(x, y + e) - self.height(x, y - e)) / (2 * e)
        top = (z - self.height(x, y)) / np.sqrt(1 + hx**2 + hy**2)
        return np.maximum.reduce([top, np.abs(x) - HALF[0], np.abs(y) - HALF[1], -z])

    def grad(self, q, e=1e-4):
        return np.stack([(self.value(q + e * a) - self.value(q - e * a)) / (2 * e)
                         for a in np.eye(3)], axis=1)


def drill_path(phantom, depth, radius=BURR_RADIUS, step=1.0):
    """Burr centres (B frame) for passes of at most 1.5 mm down to `depth`."""
    xy = np.concatenate([a + np.linspace(0, 1, int(np.linalg.norm(b - a) / step))[:, None] * (b - a)
                         for a, b in zip(WAYPOINTS[:-1], WAYPOINTS[1:])])
    passes = np.append(np.arange(1.5, depth, 1.5), depth)
    out, valid = [], []
    for i, d in enumerate(passes):
        path = xy if i % 2 == 0 else xy[::-1]
        out.append(np.column_stack([path, phantom.height(*path.T) - d + radius]))
        valid += [True] * (len(path) - 1) + [False]          # no cut between passes
    return np.concatenate(out), np.array(valid[:-1])


def scene(depth, rng, pivot_mm=1.0, reg_mm=0.5, reg_deg=0.5, noise=0.1, bias_mm=0.0,
          freeplay_mm=0.0, tilt_deg=25, flat=False, n_cut=600, n_uncut=1500,
          cut_radius=BURR_RADIUS, fit_radius=None):
    """One trial. Returns (cloud, is_cut, drill, phantom) and the true (dp, dt, Rd) corrections.

    cut_radius shapes the stone. fit_radius is what the fit assumes, the same unless given.
    """
    def unit():
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)

    phantom = Phantom(flat)
    q, valid = drill_path(phantom, depth)

    # Drill orientation wanders within a cone: smooth random tilt and spin.
    t = np.linspace(0, 1, len(q))
    wobble = np.stack([np.sin(2 * np.pi * (f * t + rng.random())) for f in (3.1, 4.7, 2.3)], axis=1)
    R = Rotation.from_rotvec(np.radians(tilt_deg) * wobble * [0.7, 0.7, 1.0]).as_matrix()

    # Cut surface: points on the burr sweep that are inside the original stone and not swept away.
    B = Drill(R, q, np.zeros(3), cut_radius, valid)
    B.R = np.broadcast_to(np.eye(3), R.shape)                # centres are q themselves
    keep = np.flatnonzero(valid)
    pool = []
    while sum(map(len, pool)) < n_cut:
        k = keep[rng.integers(len(keep), size=4000)]
        al = rng.random((4000, 1))
        n = rng.normal(size=(4000, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        x = q[k] * (1 - al) + q[k + 1] * al + B.radius * n
        x = x[phantom.value(x) < -0.02]
        pool.append(x[swept_distance(x, B, np.zeros(3))[0] > -0.02])
    cut = np.concatenate(pool)[:n_cut]

    xy = rng.uniform(-HALF + 1, HALF - 1, (3 * n_uncut, 2))
    top = np.column_stack([xy, phantom.height(*xy.T)])
    top = top[swept_distance(top, B, np.zeros(3))[0] > 0.3][:n_uncut]

    # Where things really are in the tracker frame.
    dt = reg_mm * unit()
    Rd = Rotation.from_rotvec(np.radians(reg_deg) * unit()).as_matrix()
    to_w = lambda x: (x - CENTRE) @ Rd.T + CENTRE + dt
    cloud = to_w(np.concatenate([cut, top]))
    cloud = cloud + rng.normal(0, noise, cloud.shape) + bias_mm * unit()
    is_cut = np.arange(len(cloud)) < len(cut)

    centres = to_w(q)
    R_w = Rd @ R
    if freeplay_mm:                                          # tracker reports a drifting offset
        phase = 2 * np.pi * (2 * t + rng.random())
        centres = centres + freeplay_mm * np.stack([np.cos(phase), np.sin(phase), 0 * t], axis=1)
    e = pivot_mm * unit()                                    # error the twin carries
    drill = Drill(R_w, centres - R_w @ P_TRUE, P_TRUE + e, fit_radius or cut_radius, valid)
    return (cloud, is_cut, drill, phantom), (-e, dt, Rd)


def run_trial(data, truth, mode, sigma):
    cloud, is_cut, drill, phantom = data
    res = fit(cloud, is_cut, drill, phantom, CENTRE, sigma=sigma, mode=mode)
    dp, dt, Rd = truth
    burr = np.linalg.norm(res.dp - dp)
    # Registration error at held-out points on the top of the stone.
    x = np.array([[sx * 25, sy * 15, 8.0] for sx in (-1, 0, 1) for sy in (-1, 0, 1)])
    est = (x - CENTRE) @ res.Rd.T + res.dt
    true = (x - CENTRE) @ Rd.T + dt
    return burr, float(np.linalg.norm(est - true, axis=1).mean()), res


def study(depth, trials, modes=("composite", "labeled"), sigma=0.1, seed=0, **kw):
    out = {m: [] for m in modes}
    for i in range(trials):
        data, truth = scene(depth, np.random.default_rng([seed, i, int(depth * 10)]), **kw)
        for m in modes:
            out[m].append(run_trial(data, truth, m, sigma))
    return out


def row(results):
    burr = np.array([r[0] for r in results])
    tre = np.array([r[1] for r in results])
    weak = np.mean([len(r[2].unmeasured()) for r in results])
    return (f"{np.median(burr):6.2f} {np.quantile(burr, 0.9):6.2f}   "
            f"{np.median(tre):6.2f} {np.quantile(tre, 0.9):6.2f}   {weak:4.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "synthetic.txt"))
    args = ap.parse_args()
    head = f"{'':34s} burr med  p90  reg med  p90  unmeasured dirs"
    lines = [f"{args.trials} trials, errors in mm. Injected: burr 1.0, registration 0.5 mm + 0.5 deg, "
             "noise 0.1.", "", head]

    def emit(label, res):
        lines.append(f"{label:34s} {row(res)}")
        print(lines[-1], flush=True)

    print(head)
    for depth in DEPTHS:
        for mode, res in study(depth, args.trials).items():
            emit(f"depth {depth} mm, {mode}", res)

    lines += ["", "Stress cases, labeled fit, depth 3.0 mm (and 0.5 where marked)", head]
    cases = [
        ("noise 0.3", dict(noise=0.3, sigma=0.3)),
        ("cloud bias 0.5 (camera, depth)", dict(bias_mm=0.5)),
        ("cloud bias 1.0", dict(bias_mm=1.0)),
        ("freeplay 0.5 drifting", dict(freeplay_mm=0.5)),
        ("freeplay 1.0 drifting", dict(freeplay_mm=1.0)),
        ("fixed drill orientation", dict(tilt_deg=0)),
        ("flat phantom top", dict(flat=True)),
        ("registration only, no pivot", dict(pivot_mm=0.0)),
        ("cut radius 2.1, fit assumes 1.8", dict(cut_radius=SIMULATED_CUT_RADIUS, fit_radius=BURR_RADIUS)),
        ("cut radius 2.1, fit assumes 2.1", dict(cut_radius=SIMULATED_CUT_RADIUS)),
    ]
    for label, kw in cases:
        emit(label, study(3.0, args.trials, ("labeled",), **kw)["labeled"])
    emit("fixed drill orientation, 0.5 mm",
         study(0.5, args.trials, ("labeled",), tilt_deg=0)["labeled"])

    data, truth = scene(0.5, np.random.default_rng([0, 0, 5]), flat=True)
    lines += ["", "Example report: flat top, 0.5 mm cut, one trial", run_trial(data, truth, "labeled", 0.1)[2].report()]
    print("\n".join(lines[-2:]))
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
