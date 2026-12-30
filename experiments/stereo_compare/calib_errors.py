#!/usr/bin/env python3
"""How calibration errors move stereo depth, on the rendered 6.5 mm channel.

The images are rendered with the correct camera and stay correct. Focal length, baseline
and the principal point difference between the eyes are changed only in the depth formula,
from one disparity map. A rotation between the eyes warps the right image, which is then
matched again. Run in WSL with ~/fs_venv, from this folder:

  python calib_errors.py --method sgbm_full
  python calib_errors.py --method fast_foundation_full \
      --ffs-dir ../../../external/Fast-FoundationStereo \
      --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth
  python calib_errors.py --method foundation_half --fs-dir ../../../external/FoundationStereo \
      --ckpt ~/fs_weights/pretrained_models/23-51-11

Writes results/calib_errors_<method>.csv and results/calib_errors_<method>/*.png.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import render as R
from compare import score, sgbm, upscale

HERE = Path(__file__).resolve().parent
TRUE_DEPTH = 6.5
LEVELS = {"focal_pct": (0.05, 0.1, 0.25, 0.5, 1.0), "baseline_pct": (0.05, 0.1, 0.25, 0.5, 1.0),
          "pp_px": (0.25, 0.5, 1.0, 2.0), "rot_x_deg": (0.002, 0.005, 0.01, 0.02),
          "rot_y_deg": (0.002, 0.005, 0.01, 0.02), "rot_z_deg": (0.002, 0.005, 0.01, 0.02)}
LABELS = {"focal_pct": "focal length error (%)", "baseline_pct": "baseline error (%)",
          "pp_px": "principal point difference error (px)",
          "rot_x_deg": "right eye rotation about x (deg)", "rot_y_deg": "right eye rotation about y (deg)",
          "rot_z_deg": "right eye rotation about z (deg)", "all": "all errors together (level)"}
ROT = ("rot_x_deg", "rot_y_deg", "rot_z_deg")


def matcher(a):
    """f(left, right) -> disparity in full-resolution pixels."""
    if a.method == "sgbm_full":
        return lambda l, r: sgbm(l, r, 1)
    if a.method == "fast_foundation_full":
        import ffs
        net = ffs.load(a.ffs_dir, a.ffs_ckpt)
        return lambda l, r: ffs.disparity(net, l, r, scale=1.0)
    sys.path.insert(0, str(HERE.parent / "correction_loop"))
    import stereo_depth as S
    model = S.load_model(a.fs_dir, a.ckpt)
    return lambda l, r: upscale(S.disparity(model, l, r, scale=0.5), 0.5)


def rotate_right(right, angles_deg):
    """The right image as a camera turned by these angles about its own x, y, z would see it."""
    K = np.array([[R.F, 0, R.CX_R], [0, R.F, R.CY], [0, 0, 1.0]])
    Rm = Rotation.from_rotvec(np.radians(angles_deg)).as_matrix()
    H = K @ Rm @ np.linalg.inv(K)
    return cv2.warpPerspective(right, H, (R.W, R.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def depth(disp, focal_pct=0.0, baseline_pct=0.0, pp_px=0.0):
    with np.errstate(invalid="ignore", divide="ignore"):
        z = R.F * (1 + focal_pct / 100) * R.BASE * (1 + baseline_pct / 100) / (disp + R.DOFFS + pp_px)
    return np.where(disp > 0, z, np.nan)


def evaluate(z, z0, gt):
    """Errors of a depth map z, against the truth and against the unperturbed map z0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        as_disp = R.F * R.BASE / z - R.DOFFS            # so compare.score() can read it
    s = score(as_disp, gt)
    ok = np.isfinite(z)
    both = ok & np.isfinite(z0)
    shift = z[both] - z0[both]
    return dict(depth_abs_err_mm=float(np.median(np.abs(z[ok] - gt["z"][ok]))),
                shift_median_mm=float(np.median(shift)),
                shift_abs_median_mm=float(np.median(np.abs(shift))),
                shift_abs_p95_mm=float(np.percentile(np.abs(shift), 95)),
                channel_depth_mm=s["channel_depth_mm"],
                channel_depth_err_mm=s["channel_depth_mm"] - TRUE_DEPTH,
                valid=float(ok.mean()))


def run(match, along, draws):
    left, right, gt = R.pair(depth=TRUE_DEPTH, along=along)
    disp0 = match(left, right)
    z0 = depth(disp0)
    rows = []

    def add(error, value, draw, z):
        rows.append(dict(error=error, value=value, draw=draw, **evaluate(z, z0, gt)))
        r = rows[-1]
        print(f"{error:12s} {value:+8.3f} draw {draw}  abs {r['depth_abs_err_mm']:.3f}  "
              f"shift {r['shift_median_mm']:+.3f}  channel err {r['channel_depth_err_mm']:+.3f}  "
              f"valid {r['valid']:.3f}", flush=True)

    for error, levels in LEVELS.items():
        add(error, 0.0, 0, z0)
        for value in [s * v for v in levels for s in (-1, 1)]:
            if error in ROT:
                angles = [value if e == error else 0.0 for e in ROT]
                add(error, value, 0, depth(match(left, rotate_right(right, angles))))
            else:
                add(error, value, 0, depth(disp0, **{error: value}))

    rng = np.random.default_rng(0)
    for level in range(1, max(len(v) for v in LEVELS.values()) + 1):
        for draw in range(draws):
            e = {k: rng.choice((-1, 1)) * v[min(level, len(v)) - 1] for k, v in LEVELS.items()}
            disp = match(left, rotate_right(right, [e[k] for k in ROT]))
            add("all", float(level), draw, depth(disp, e["focal_pct"], e["baseline_pct"], e["pp_px"]))
    return rows


def plot(rows, folder, method):
    try:
        import matplotlib
    except ImportError:                                  # fs_venv has none
        print(f"no matplotlib here; plot with: python3 calib_errors.py --method {method} --plot-only")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for error, label in LABELS.items():
        sub = [r for r in rows if r["error"] == error]
        x = sorted({r["value"] for r in sub})
        fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
        for key, name, colour, marker in (("depth_abs_err_mm", "absolute depth error (median)", "#2a78d6", "o"),
                                          ("channel_depth_err_mm", "channel depth error", "#eb6834", "s")):
            per_x = [[r[key] for r in sub if r["value"] == v] for v in x]
            mid = [np.median(p) for p in per_x]
            ax.plot(x, mid, color=colour, lw=2, marker=marker, ms=6, label=name)
            if error == "all":
                ax.fill_between(x, [min(p) for p in per_x], [max(p) for p in per_x], color=colour, alpha=0.15, lw=0)
        ax.axhline(0.5, color="#8a8983", lw=1, ls="--")
        ax.annotate("0.5 mm", (x[0], 0.5), color="#52514e", fontsize=8, va="bottom")
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        ax.set_xlabel(label)
        ax.set_ylabel("mm")
        ax.set_title(f"6.5 mm channel, {method}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e7e6e2", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
        fig.tight_layout()
        fig.savefig(folder / f"{error}.png", bbox_inches="tight")
        plt.close(fig)


def limits(rows, target=0.5):
    """Smallest error size at which the median depth shift reaches `target` mm (worse sign)."""
    for error in LEVELS:
        found = []
        for sign in (-1, 1):
            sub = sorted((abs(r["value"]), r["shift_abs_median_mm"]) for r in rows
                         if r["error"] == error and r["value"] * sign >= 0)
            size, shift = np.array(sub).T
            over = np.flatnonzero(shift >= target)
            if over.size:
                k = over[0]
                found.append(np.interp(target, shift[k - 1:k + 1], size[k - 1:k + 1]))
        largest = max(LEVELS[error])
        print(f"{error:12s} depth off by {target} mm at " + (f"{min(found):.4f}" if found else f"more than {largest}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="sgbm_full", choices=("sgbm_full", "foundation_half", "fast_foundation_full"))
    ap.add_argument("--along", default="y", choices=("x", "y"))
    ap.add_argument("--draws", type=int, default=10, help="random sign draws per level, all errors together")
    ap.add_argument("--fs-dir")
    ap.add_argument("--ckpt")
    ap.add_argument("--ffs-dir")
    ap.add_argument("--ffs-ckpt")
    ap.add_argument("--plot-only", action="store_true", help="redraw the plots and limits from the CSV")
    a = ap.parse_args()
    out = HERE / "results"
    if a.plot_only:
        with open(out / f"calib_errors_{a.method}.csv", newline="") as f:
            rows = [{k: v if k == "error" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        plot(rows, out / f"calib_errors_{a.method}", a.method)
        limits(rows)
        return
    rows = run(matcher(a), a.along, a.draws)
    with open(out / f"calib_errors_{a.method}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    plot(rows, out / f"calib_errors_{a.method}", a.method)
    limits(rows)


if __name__ == "__main__":
    main()
