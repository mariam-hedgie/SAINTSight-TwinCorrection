"""Week 1 figures from exported runs. No reconstruction or correction."""

import csv
import json

import cv2
import matplotlib
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .checks import snapshot_difference
from .landmarks import xyz
from .paths import external
from .poses_csv import read_timed

COLORS = ["#155D73", "#D77321", "#754D9C", "#008472", "#B53755"]


def save(fig, out, stem):
    fig.savefig(out / (stem + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def show_images(out, stem, images):
    """Draw labeled RGB views with image dimensions in px."""
    fig, axs = plt.subplots(1, len(images), figsize=(12, 5.6), layout="constrained", squeeze=False)
    for ax, (title, img) in zip(axs[0], images):
        if img is None:
            raise ValueError(f"Missing {title}")
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}   ·   {img.shape[1]} × {img.shape[0]} px", fontsize=16)
        ax.axis("off")
    save(fig, out, stem)


def detected(calib):
    """Choose a real exported left image with the most detectable marker IDs."""
    cfg = yaml.safe_load((calib / "charuco.yaml").read_text())
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    detector = cv2.aruco.ArucoDetector(dictionary)
    best = 0
    result = None
    for path in sorted((calib / "images").glob("left_*.png")):
        img = cv2.imread(str(path))
        corners, ids, _ = detector.detectMarkers(img)
        if ids is not None and len(ids) > best:
            best = len(ids)
            result = (
                f"ChArUco   ·   {best} markers",
                cv2.aruco.drawDetectedMarkers(img, corners, ids),
            )
    if result is None:
        raise ValueError("No markers detected")
    return result


def load_grid(folder):
    """Unique removed (i,j,k), grid counts and volume-local voxel spacing in mm."""
    with np.load(folder / "gt/removed_voxels.npz") as data:
        idx = np.unique(data["indices"], axis=0)
        count = data["volume_count"]
        spacing = 1000 * data["volume_dims"] / count
    if not len(idx) or np.any(idx < 0) or np.any(idx >= count):
        raise ValueError(f"Empty or invalid voxel set in {folder}")
    return set(map(tuple, idx)), count, spacing


def tip_track(folder, filename):
    """Elapsed s and W tip positions in mm from marker body poses and the run's pivot."""
    tf = yaml.safe_load((folder / "tf.yaml").read_text())
    p = xyz(tf["TF marker_body-drill_tip"]["transformation"]["position"])
    t, poses = read_timed(folder / filename)
    return t - t[0], 1000 * (poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(p))


def format_views(fig, axes, points, spacing):
    """Equal millimetre scales with a margin even for one voxel."""
    lo, hi = points.min(0), points.max(0)
    mid = (lo + hi) / 2
    radius = max((hi - lo).max() * 0.6, 2 * max(spacing))
    for ax, j in zip(axes, [1, 2]):
        ax.set(xlim=(mid[0] - radius, mid[0] + radius), ylim=(mid[j] - radius, mid[j] + radius))
        ax.set_axisbelow(True)
        ax.grid(alpha=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=len(labels), frameon=False, fontsize=12
    )


def spot_plot(out, spot, prediction):
    """Check a predicted volume index against the bag, alpha snapshots and PLY centres."""
    indices, count, mm = load_grid(spot)
    saved = snapshot_difference(spot, count)
    if indices != saved:
        raise ValueError("One-voxel bag and PNG sets differ")
    with (spot / "gt/removed_cumulative.ply").open() as stream:
        for line in stream:
            if line.strip() == "end_header":
                break
        cloud = np.loadtxt(stream, ndmin=2, usecols=(0, 1, 2)) * 1000
    centres = (np.array(sorted(indices)) + 0.5 - count / 2) * mm
    if cloud.shape != centres.shape or not np.allclose(cloud, centres, atol=1e-6, rtol=0):
        raise ValueError("One-voxel cloud centres disagree with the bag")
    pred = np.asarray(prediction)
    if pred.shape != (3,) or np.any(pred < 0) or np.any(pred >= count):
        raise ValueError("Prediction outside the volume")
    target = (pred + 0.5 - count / 2) * mm
    nearest = np.argmin(np.linalg.norm(centres - target, axis=1))
    actual = tuple(int(i) for i in sorted(indices)[nearest])
    expected = tuple(int(i) for i in pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for ax, j in zip(axes, [1, 2]):
        ax.scatter(*centres[:, [0, j]].T, s=80, color=COLORS[0], label="Removed centres")
        ax.scatter(*target[[0, j]], marker="x", s=140, color=COLORS[1], lw=3, label="Prediction")
        ax.set(xlabel="Volume x (mm)", ylabel=f"Volume {'xyz'[j]} (mm)", aspect="equal")
    format_views(fig, axes, np.vstack([centres, target]), mm)
    fig.suptitle(f"Predicted index {expected}    ·    Nearest removed index {actual}", fontsize=16)
    print(
        f"Prediction {expected}, nearest {actual}, PNG column/row/slice {(actual[0], int(count[1]) - 1 - actual[1], actual[2])}"
    )
    save(fig, out, "one_voxel")
    return expected in indices


def overlap(out, A, B, count, mm, label):
    """Two projections of the 3D index-set differences, volume coordinates in mm."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    for ax, j in zip(axes, [1, 2]):
        for group, name, color in zip(
            [A & B, A - B, B - A], ["Both", "True only", "Tracker only"], COLORS
        ):
            pts = (np.asarray(sorted(group)).reshape(-1, 3) + 0.5 - count / 2) * mm
            ax.scatter(
                pts[:, 0],
                pts[:, j],
                s=28 if len(A | B) < 100 else 7,
                label=f"{name} ({len(group):,})",
                color=color,
                alpha=0.8,
            )
        ax.set(xlabel="Volume x (mm)", ylabel=f"Volume {'xyz'[j]} (mm)", aspect="equal")
    format_views(fig, axes, (np.asarray(sorted(A | B)) + 0.5 - count / 2) * mm, mm)
    fig.suptitle(f"Removed voxels   ·   true vs {label}", fontsize=17)
    save(fig, out, "removed_gt_vs_baseline")


def make_figures(out, gt, repeat, calib, spot, prediction, variant=None):
    """Produce five PNGs and per-run CSV from external runs, time in s and lengths in mm."""
    out = external(out)
    out.mkdir(exist_ok=True, parents=True)
    if gt.resolve() == repeat.resolve():
        raise ValueError("Supply a distinct repeat run")
    variants = sorted(p.parent for p in (gt / "baseline").glob("*/meta.yaml"))
    if not variants:
        raise ValueError("Missing baseline variants")
    chosen = variant or (
        "combined" if any(p.name == "combined" for p in variants) else variants[0].name
    )
    if chosen not in [p.name for p in variants]:
        raise ValueError("Unknown baseline variant")
    A, count, mm = load_grid(gt)
    t, true = tip_track(gt, "motion_true.csv")
    for name in ("tf.yaml", "motion_true.csv"):
        if (gt / name).read_bytes() != (repeat / name).read_bytes():
            raise ValueError(f"Repeat differs in {name}")
    rows = []
    fig, ax = plt.subplots(figsize=(12, 5.4), layout="constrained")
    for n, folder in enumerate([gt, repeat, *variants]):
        meta = yaml.safe_load((folder / "meta.yaml").read_text())
        settings = (
            yaml.safe_load((folder / "sealed/error_truth.yaml").read_text()) if n >= 2 else {}
        )
        B, shape, voxel = load_grid(folder)
        if not np.array_equal(count, shape) or not np.allclose(mm, voxel):
            raise ValueError("Grid mismatch")
        times, tip = tip_track(folder, "motion_tracker.csv" if n >= 2 else "motion_true.csv")
        if not np.array_equal(t, times) or (n == 1 and not np.array_equal(tip, true)):
            raise ValueError("Mismatched reference motion or sample times")
        shift = np.linalg.norm(tip - true, axis=1)
        if n >= 2:
            ax.plot(t, shift, label=folder.name, color=COLORS[(n - 2) % len(COLORS)], lw=1.8)
            if folder.name == chosen:
                overlap(out, A, B, count, mm, chosen)
        rows.append(
            {
                "run": folder.name,
                "role": ["true", "repeat", "baseline"][min(n, 2)],
                "seed": settings.get("seed", ""),
                "sources": ",".join(settings.get("sources", [])),
                "settings": json.dumps(settings.get("config", {}), sort_keys=True),
                "burr_diameter_mm": meta["burr_diameter_mm"],
                "threshold": meta["voxel_removal_threshold"],
                "removed_voxels": len(B),
                "removed_mm3": len(B) * np.prod(mm),
                "dice": 2 * len(A & B) / (len(A) + len(B)),
                "mean_tip_shift_mm": shift.mean(),
            }
        )
    ax.set(xlabel="Elapsed motion time (s)", ylabel="Tip shift in W (mm)", ylim=(0, None))
    ax.grid(alpha=0.22)
    ax.legend()
    ax.set_title("Distance from the true drill tip", fontsize=17)
    save(fig, out, "error_model")
    with (out / "numbers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    show_images(
        out,
        "stereo_pair",
        [
            (side.title(), cv2.imread(str(gt / "gt" / (side + ".png"))))
            for side in ("left", "right")
        ],
    )
    show_images(out, "charuco_detected", [detected(calib)])
    spot_plot(out, spot, prediction)
