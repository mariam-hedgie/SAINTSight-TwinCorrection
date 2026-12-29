#!/usr/bin/env python3
"""SAINT's removed voxels against a 1.8 mm capsule swept along the burr centre path.

Run in WSL (numpy, scipy, yaml, pillow, matplotlib), from this folder:

  python3 compare_capsule.py ~/saint_runs/sim/runs/run01 \
      --phantom ~/ros_ws/src/saint/volumetric_drilling_saint/resources/ros2_test_assets/phantom01/phantom01.yaml \
      --repeat ~/saint_runs/sim/runs/repeat

Two paths are swept. "commanded" is the published drill pose (motion_true.csv), which is what
a capsule model in the twin would get. "actual" is where the simulator's burr really went
(the proxy position in physics_log.csv), which leaves out the drill lag. Everything is in the
volume (phantom CT) frame, mm. Reads the run folder, writes only to results/.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "sim_data"))
sys.path.insert(0, str(HERE.parent / "fixed_error_fit"))
from fit import Drill, swept_distance                                   # noqa: E402
from saintsim.scoring import compare_grids                              # noqa: E402

RADIUS = 1.8


def before_bone(run, count):
    """Occupancy [i, j, k] of the snapshot taken after the 3 s hold, as checks.py reads it."""
    from PIL import Image
    files = sorted((run / "before").glob("plane*.png"), key=lambda p: int(p.stem[5:]))
    bone = np.stack([np.asarray(Image.open(f).getchannel("A"))[::-1, :].T > 127 for f in files], axis=2)
    if bone.shape != tuple(count):
        raise SystemExit(f"before snapshot is {bone.shape}, volume is {tuple(count)}")
    return bone


def load_run(run):
    with np.load(run / "gt/removed_voxels.npz") as z:
        return dict(idx=np.unique(z["indices"], axis=0), events=len(z["event_stamp"]),
                    count=z["volume_count"].astype(int), dims=z["volume_dims"] * 1000,
                    pos=z["volume_position"] * 1000, quat=z["volume_quat_xyzw"])


def world_to_volume(phantom_yaml, gt):
    """(R, t) with p_volume = R p_world + t, mm. The volume sits in a static parent body."""
    adf = yaml.safe_load(Path(phantom_yaml).read_text())
    loc = adf["BODY phantom01_Anatomical_Origin"]["location"]
    Rb = Rotation.from_euler("xyz", [loc["orientation"][k] for k in "rpy"]).as_matrix()
    tb = np.array([loc["position"][k] for k in "xyz"]) * 1000
    Rv = Rb @ Rotation.from_quat(gt["quat"]).as_matrix()
    tv = tb + Rb @ gt["pos"]
    return Rv.T, -Rv.T @ tv


def commanded_path(run, R_vw, t_vw):
    """Marker orientations and origins in the volume frame, and the tip offset, from the run."""
    tf = yaml.safe_load((run / "tf.yaml").read_text())["TF marker_body-drill_tip"]["transformation"]
    p0 = np.array([tf["position"][k] for k in "xyz"]) * 1000
    m = np.genfromtxt(run / "motion_true.csv", delimiter=",", names=True)
    R = R_vw @ Rotation.from_quat(np.stack([m[k] for k in ("rx", "ry", "rz", "rw")], 1)).as_matrix()
    o = np.stack([m[k] for k in "xyz"], 1) * 1000 @ R_vw.T + t_vw
    return Drill(R=R, o=o, p0=p0, radius=RADIUS)


def actual_path(run, gt, voxel):
    """Burr centre from the physics log, after the motion starts, plus the largest lag (mm)."""
    log = np.genfromtxt(run / "physics_log.csv", delimiter=",", names=True, invalid_raise=False)
    log = log[np.isfinite(log["tip_err_mm"])]
    removing = np.flatnonzero(log["removed"] > 0)
    start = removing[len(removing) - gt["events"]]       # earlier removals belong to the hold
    log = log[start:]

    def mm(prefix):
        idx = np.stack([log[f"{prefix}_{a}"] for a in "ijk"], 1)
        return -gt["dims"] / 2 + idx * voxel
    proxy, goal = mm("proxy"), mm("goal")
    keep = np.r_[True, np.linalg.norm(np.diff(proxy, axis=0), axis=1) > 0]
    pts = proxy[keep]
    drill = Drill(R=np.tile(np.eye(3), (len(pts), 1, 1)), o=pts, p0=np.zeros(3), radius=RADIUS)
    return drill, goal, float(log["tip_err_mm"].max())


def capsule(drill, bone, gt, voxel, radius):
    """Voxel indices that were bone and lie within `radius` of the swept path."""
    path = drill.centres(np.zeros(3))
    pad = radius + 1.0
    lo = np.clip(np.floor((path.min(0) - pad + gt["dims"] / 2) / voxel).astype(int), 0, gt["count"])
    hi = np.clip(np.ceil((path.max(0) + pad + gt["dims"] / 2) / voxel).astype(int), 0, gt["count"])
    local = np.argwhere(bone[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
    centres = -gt["dims"] / 2 + (local + 0.5) * voxel
    d = swept_distance(centres, drill, np.zeros(3))[0] + drill.radius
    return local, d, local[d <= radius]


def grid(idx, gt, voxel):
    return set(map(tuple, idx)), gt["count"], voxel


def cross_section(path, bone, saint, cap, voxel):
    """The plane through the most removed voxels, normal to the axis the removal is shortest along."""
    axis = int(np.argmin(np.ptp(saint, axis=0)))
    values, counts = np.unique(saint[:, axis], return_counts=True)
    k = int(values[counts.argmax()])
    u, v = [a for a in range(3) if a != axis]
    lab = np.take(bone, k, axis=axis).astype(int)                        # 0 empty, 1 bone
    s = {tuple(p[[u, v]]) for p in saint if p[axis] == k}
    c = {tuple(p[[u, v]]) for p in cap if p[axis] == k}
    for cells, value in ((s & c, 2), (s - c, 3), (c - s, 4)):
        for i, j in cells:
            lab[i, j] = value
    every = np.array(sorted(s | c))
    lo, hi = every.min(0) - 8, every.max(0) + 9
    lo = np.maximum(lo, 0)
    crop = lab[lo[0]:hi[0], lo[1]:hi[1]].T
    colours = ["#ffffff", "#e7e6e2", "#8a8983", "#2a78d6", "#eb6834"]
    names = ["no bone", "bone left", "removed in both", "SAINT only", "capsule only"]
    ext = [0, crop.shape[1] * voxel[u], 0, crop.shape[0] * voxel[v]]
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    ax.imshow(crop, cmap=ListedColormap(colours), vmin=0, vmax=4, origin="lower",
              interpolation="nearest", extent=ext, aspect="equal")
    ax.set_xlabel(f"volume {'xyz'[u]} (mm)")
    ax.set_ylabel(f"volume {'xyz'[v]} (mm)")
    ax.set_title(f"SAINT against the capsule, commanded path\nslice {'xyz'[axis]} = {k}", fontsize=10)
    ax.legend(handles=[Patch(fc=c, ec="#8a8983", label=n) for c, n in zip(colours, names)],
              loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--phantom", required=True, help="phantom ADF, for the parent body pose")
    ap.add_argument("--repeat", type=Path, help="a second run of the same motion, for the noise floor")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()

    gt = load_run(a.run)
    voxel = gt["dims"] / gt["count"]
    bone = before_bone(a.run, gt["count"])
    saint = gt["idx"]
    if not bone[tuple(saint.T)].all():
        raise SystemExit("removed voxels are not all bone in the before snapshot: index mapping is wrong")
    R_vw, t_vw = world_to_volume(a.phantom, gt)
    cmd = commanded_path(a.run, R_vw, t_vw)
    act, goal, lag = actual_path(a.run, gt, voxel)

    # The logged goal is the commanded position seen by the simulator: it checks the frame chain.
    tips = cmd.centres(np.zeros(3))
    miss = np.sqrt(((goal[::20, None] - tips[None]) ** 2).sum(2)).min(1)
    print(f"frame check, logged goal to commanded path: median {np.median(miss):.3f} mm, max {miss.max():.3f} mm")

    rows, sets = [], {}
    for name, drill in (("commanded", cmd), ("actual", act)):
        cand, dist, cap = capsule(drill, bone, gt, voxel, RADIUS)
        sets[name] = cap
        fits = []
        for radius in np.arange(1.5, 2.41, 0.05):
            other = cand[dist <= radius]
            r = compare_grids(grid(saint, gt, voxel), grid(other, gt, voxel))
            fits.append((r["dice"], round(float(radius), 2), r))
        for label, radius, r in (("1.8 mm", RADIUS, compare_grids(grid(saint, gt, voxel), grid(cap, gt, voxel))),
                                 ("best radius", max(fits)[1], max(fits)[2])):
            rows.append(dict(comparison=f"SAINT vs capsule, {name} path, {label}", radius_mm=radius, **r))
    if a.repeat:
        other = load_run(a.repeat)
        r = compare_grids(grid(saint, gt, voxel), grid(other["idx"], gt, voxel))
        rows.append(dict(comparison="SAINT vs SAINT, same motion repeated", radius_mm="", **r))

    saint_mm3 = len(saint) * float(np.prod(voxel))
    a.out.mkdir(parents=True, exist_ok=True)
    keys = ["comparison", "radius_mm", "dice", "hd95_mm", "removed_voxels", "removed_mm3", "extra_mm3", "missed_mm3"]
    with open(a.out / "capsule_vs_saint.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    cross_section(a.out / "cross_section.png", bone, saint, sets["commanded"], voxel)

    print(f"SAINT removed {len(saint)} voxels, {saint_mm3:.1f} mm^3; voxel {voxel.round(3)} mm; "
          f"largest drill lag {lag:.2f} mm")
    for r in rows:
        print(f"{r['comparison']:48s} r={r['radius_mm']!s:5s} Dice {r['dice']:.3f} HD95 {r['hd95_mm']:.2f} "
              f"vol {r['removed_mm3']:.1f} extra {r['extra_mm3']:.1f} missed {r['missed_mm3']:.1f}")


if __name__ == "__main__":
    main()
