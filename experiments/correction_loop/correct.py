#!/usr/bin/env python3
"""Cavity point cloud -> pivot offset -> corrected replay. First test, no real stereo yet.

Idea: the twin replays the drilling with a (possibly wrong) pivot calibration. A
measured cavity cloud says where the cavity really is. Registering the two gives a
translation. A 3x3 matrix J maps a marker-frame pivot offset (mm) to the cavity
translation it causes, so the translation gives back the pivot error, and
--pivot-offset-mm in run_replay.py applies the fix.

Stand-in for stereo (this version): the "measured" cloud is the surface of the
cavity from a reference replay (default calibration), with Gaussian noise and
subsampling added. Swap in a FoundationStereo cloud later; nothing else changes.

Commands (run in WSL, same env as compare_volumes.py):
  jacobian  fit J from the default run and the six +-1 mm runs
  estimate  one twin run vs one measured run -> offset to feed back
  loo       leave-one-out on the six cases, with noise
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import nrrd
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration_sensitivity"))
from compare_volumes import compare, find_flips, load_stack  # noqa: E402

AXES = {"x": 0, "y": 1, "z": 2}


def load_reference(path):
    ref, header = nrrd.read(path)
    anatomy = (ref > 0).any(axis=0)
    spacing = np.linalg.norm(header["space directions"][-3:].astype(float), axis=1)
    return anatomy, spacing


_CACHE = {}


def removed_mask(run, anatomy):
    """Removed bone of a replay, in the segmentation's voxel grid."""
    key = str(Path(run).resolve())
    if key not in _CACHE:
        before = load_stack(Path(run) / "before")
        with contextlib.redirect_stdout(io.StringIO()):
            flips = find_flips(before, anatomy)
        after = np.flip(load_stack(Path(run) / "after"), flips)
        _CACHE[key] = anatomy & np.flip(before, flips) & ~after
    return _CACHE[key]


def cavity_surface(gone, anatomy, spacing):
    """Cavity walls and floor in mm: removed voxels that touch bone that is still there.
    The open top of the cavity is left out, as a camera would not see it as a wall."""
    shell = gone & ~binary_erosion(gone)
    kept = binary_dilation(anatomy & ~gone)
    return np.argwhere(shell & kept) * spacing


def fake_stereo(points, sigma_mm, keep, rng, bias_mm=(0.0, 0.0, 0.0)):
    """Measured cloud stand-in: random subsample, Gaussian noise, and an optional rigid bias
    (volume-frame mm). The bias stands for a camera pose error or a stereo depth offset: the
    whole cloud sits that far from where it should, which noise averaging cannot remove."""
    n = max(1, int(len(points) * keep))
    pts = points[rng.choice(len(points), n, replace=False)]
    return pts + rng.normal(0, sigma_mm, pts.shape) + np.asarray(bias_mm, float)


def register_translation(src, dst, iters=50, trim=0.9):
    """Translation t that moves src onto dst (point-to-point ICP, worst 10% dropped).
    Also returns the RMS residual and the smallest eigenvalue ratio of the
    correspondence geometry (small = the cavity lets the cloud slide)."""
    t = dst.mean(0) - src.mean(0)
    tree = cKDTree(dst)
    for _ in range(iters):
        d, idx = tree.query(src + t)
        keep = d <= np.quantile(d, trim)
        new = (dst[idx[keep]] - src[keep]).mean(0)
        if np.linalg.norm(new - t) < 1e-4:
            t = new
            break
        t = new
    d, idx = tree.query(src + t)
    keep = d <= np.quantile(d, trim)
    # Surface normals from the destination neighbourhood, to see which directions are pinned.
    nb = tree.query(dst[idx[keep]], k=12)[1]
    normals = []
    for pts in dst[nb]:
        w, v = np.linalg.eigh(np.cov(pts.T))
        normals.append(v[:, 0])
    normals = np.array(normals)
    ev = np.linalg.eigvalsh(normals.T @ normals / len(normals))
    return t, float(np.sqrt((d[keep] ** 2).mean())), float(ev[0] / ev[-1])


def case_runs(runs_dir):
    """name -> (axis index, sign) for the six pivot runs."""
    cases = {}
    for ax in "xyz":
        for s, tag in ((1, "+1mm"), (-1, "-1mm")):
            name = f"pivot_{ax}{tag}"
            if (Path(runs_dir) / name).is_dir():
                v = np.zeros(3)
                v[AXES[ax]] = s
                cases[name] = v
    return cases


def fit_jacobian(runs_dir, anatomy, spacing, skip=(), verbose=False):
    """Least squares J with cavity_translation ~= J @ pivot_offset (mm)."""
    base = cavity_surface(removed_mask(Path(runs_dir) / "default", anatomy), anatomy, spacing)
    offs, shifts = [], []
    for name, v in case_runs(runs_dir).items():
        if name in skip:
            continue
        pts = cavity_surface(removed_mask(Path(runs_dir) / name, anatomy), anatomy, spacing)
        t, rms, _ = register_translation(base, pts)
        offs.append(v)
        shifts.append(t)
        if verbose:
            print(f"  {name}: cavity shift {np.round(t, 2)} mm, rms {rms:.2f}")
    X, Y = np.array(offs), np.array(shifts)
    J = np.linalg.lstsq(X, Y, rcond=None)[0].T
    return J


def estimate(twin_pts, measured_pts, J):
    """Pivot error the twin carries: J^-1 times the translation taking truth onto the twin."""
    t, rms, pin = register_translation(measured_pts, twin_pts)
    return np.linalg.solve(J, t), t, rms, pin


def cmd_jacobian(a):
    anatomy, spacing = load_reference(a.reference)
    J = fit_jacobian(a.runs, anatomy, spacing, verbose=True)
    print("J (rows: volume x,y,z mm; cols: marker x,y,z mm):\n", np.round(J, 3))
    print("singular values:", np.round(np.linalg.svd(J)[1], 3))
    if a.out:
        Path(a.out).write_text(json.dumps(J.tolist()))


def cmd_estimate(a):
    anatomy, spacing = load_reference(a.reference)
    J = np.array(json.loads(Path(a.jacobian).read_text()))
    rng = np.random.default_rng(a.seed)
    twin = cavity_surface(removed_mask(a.twin, anatomy), anatomy, spacing)
    truth = cavity_surface(removed_mask(a.measured, anatomy), anatomy, spacing)
    meas = fake_stereo(truth, a.sigma, a.keep, rng, a.bias)
    d_hat, t, rms, pin = estimate(twin, meas, J)
    applied = np.array(a.applied, float)
    fix = applied - d_hat
    print(f"translation {np.round(t, 3)} mm, rms {rms:.3f}, pinning {pin:.2f}")
    print(f"estimated pivot error {np.round(d_hat, 3)} mm (applied {applied})")
    print(f"--pivot-offset-mm {fix[0]:.3f} {fix[1]:.3f} {fix[2]:.3f}")


def cmd_loo(a):
    """Leave one case out when fitting J, then estimate that case from a noisy cloud.
    Reports the estimated pivot error and the 'residual' offset that would remain."""
    anatomy, spacing = load_reference(a.reference)
    base_mask = removed_mask(Path(a.runs) / "default", anatomy)
    truth = cavity_surface(base_mask, anatomy, spacing)
    cases = case_runs(a.runs)
    print(f"sigma {a.sigma} mm, keep {a.keep:.0%}, {a.trials} noise draws per case")
    print(f"{'case':12s} {'est (mm)':>24s} {'residual |mm|':>14s}")
    allres = []
    for name, v in cases.items():
        J = fit_jacobian(a.runs, anatomy, spacing, skip=(name,)) if a.strict else None
        if J is None:
            J = fit_jacobian(a.runs, anatomy, spacing)
        twin = cavity_surface(removed_mask(Path(a.runs) / name, anatomy), anatomy, spacing)
        ests = []
        for k in range(a.trials):
            rng = np.random.default_rng(k)
            d_hat = estimate(twin, fake_stereo(truth, a.sigma, a.keep, rng, a.bias), J)[0]
            ests.append(d_hat)
        m = np.mean(ests, 0)
        res = np.linalg.norm(v - m)
        allres.append(res)
        print(f"{name:12s} {str(np.round(m, 2)):>24s} {res:14.2f}")
    print(f"mean residual {np.mean(allres):.2f} mm (injected 1.00 mm)")


def cmd_plan(a):
    """Offsets to feed back, one line per twin run: name, then x y z.
    J is fitted without the twin itself, so an axis run never calibrates its own
    correction; a combined-axis twin is not among the six, so it is fully held out."""
    anatomy, spacing = load_reference(a.reference)
    truth = cavity_surface(removed_mask(Path(a.runs) / "default", anatomy), anatomy, spacing)
    for name in a.twins:
        twin_dir = Path(a.twin_root) / name
        applied = np.array(json.loads(a.applied)[name], float)
        J = fit_jacobian(a.runs, anatomy, spacing, skip=(name,))
        twin = cavity_surface(removed_mask(twin_dir, anatomy), anatomy, spacing)
        meas = fake_stereo(truth, a.sigma, a.keep, np.random.default_rng(a.seed), a.bias)
        d_hat = estimate(twin, meas, J)[0]
        fix = applied - d_hat
        print(f"{name} {fix[0]:.3f} {fix[1]:.3f} {fix[2]:.3f}  # applied {applied}, est {np.round(d_hat, 2)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("jacobian", cmd_jacobian), ("estimate", cmd_estimate), ("loo", cmd_loo), ("plan", cmd_plan)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--reference", required=True, help="pre-drill .seg.nrrd")
        if name != "estimate":
            p.add_argument("--runs", required=True, help="folder with default and pivot_* runs")
        if name == "jacobian":
            p.add_argument("--out")
        if name == "estimate":
            p.add_argument("--twin", required=True, help="replay run carrying the pivot error")
            p.add_argument("--measured", required=True, help="replay run standing in for the real cavity")
            p.add_argument("--jacobian", required=True)
            p.add_argument("--applied", type=float, nargs=3, required=True,
                           help="pivot offset (mm) the twin run was made with")
        if name == "plan":
            p.add_argument("--twin-root", required=True, help="folder holding the twin runs")
            p.add_argument("--twins", nargs="+", required=True)
            p.add_argument("--applied", required=True, help='JSON {"run name": [x, y, z] mm}')
        if name in ("estimate", "loo", "plan"):
            p.add_argument("--sigma", type=float, default=0.2, help="cloud noise, mm")
            p.add_argument("--keep", type=float, default=0.3, help="fraction of surface points kept")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--bias", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                           help="rigid bias of the measured cloud, volume-frame mm (pose or depth error)")
        if name == "loo":
            p.add_argument("--trials", type=int, default=5)
            p.add_argument("--strict", action="store_true", help="refit J without the tested case")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
