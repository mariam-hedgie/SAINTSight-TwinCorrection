#!/usr/bin/env python3
"""Compare correction methods and camera-pose options by re-running the simulator.

For each error variant of a finished ground-truth run: estimate a correction from the
cavity surface, apply it to the tracker trajectory, re-run AMBF with that trajectory,
and score removed-bone Dice against ground truth.

Methods: translation ICP and rigid point-to-plane ICP. Camera pose: known exactly,
off by 0.5 mm, or estimated from the tracked drill tip (which carries the tracker error).

The measured cloud is the simulator's own cavity surface plus noise, not stereo.

Run in WSL with the sim environment sourced:
  python3 compare_options.py --repo ~/saint_w1/repo --runs ~/saint_runs/sim/runs
"""
import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

SIM = Path(__file__).resolve().parents[2] / "sim_data"
sys.path.insert(0, str(SIM))
from saintsim.checks import snapshot_difference  # noqa: E402,F401
from saintsim.poses_csv import read_timed, write_poses  # noqa: E402
from saintsim.scoring import compare_grids, load_grid  # noqa: E402
from twin_correction.correct_twin import METHODS  # noqa: E402

NOISE_M, KEEP, POSE_BIAS_M, TIP_NOISE_M = 0.2e-3, 0.3, 0.5e-3, 0.5e-3


def occupancy(folder):
    from PIL import Image

    files = sorted(folder.glob("plane*.png"), key=lambda p: int(p.stem[5:]))
    return np.stack([np.asarray(Image.open(p).getchannel("A"))[::-1, :].T > 127 for p in files], 2)


class Volume:
    """Voxel indices <-> world metres for the run's phantom."""

    def __init__(self, gt):
        with np.load(gt / "gt/removed_voxels.npz") as d:
            self.pos, self.dims = d["volume_position"], d["volume_dims"]
            self.R = Rotation.from_quat(d["volume_quat_xyzw"]).as_matrix()
            self.size = self.dims / d["volume_count"]
        # volume_info gives the pose in the parent body; the parent is placed in the ADF.
        adf = yaml.safe_load(Path(yaml.safe_load((gt / "meta.yaml").read_text())["phantom"]).read_text())
        volume = adf[adf["volumes"][0]]
        place = adf[volume["parent"]]["location"]
        self.parent_R = Rotation.from_euler("xyz", [place["orientation"][k] for k in "rpy"]).as_matrix()
        self.parent_pos = np.array([place["position"][k] for k in "xyz"])
        self.before = occupancy(gt / "before")

    def world(self, idx):
        local = (-self.dims / 2 + (idx + 0.5) * self.size) @ self.R.T + self.pos
        return local @ self.parent_R.T + self.parent_pos

    def surface(self, removed):
        """Cavity walls and floor: removed voxels touching bone that remains."""
        idx = np.array(sorted(removed))
        lo = np.maximum(idx.min(0) - 2, 0)
        hi = np.minimum(idx.max(0) + 3, self.before.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        gone = np.zeros(hi - lo, bool)
        gone[tuple((idx - lo).T)] = True
        shell = gone & binary_dilation(self.before[box] & ~gone)
        return self.world(np.argwhere(shell) + lo)


def tips(poses, pivot):
    return poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(pivot)


def kabsch(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, dst.mean(0) - src.mean(0) @ R.T


def correction(vol, gt, variant, method, pose, pivot):
    """Corrected tracker trajectory for one variant."""
    truth = vol.surface(load_grid(gt)[0])
    twin = vol.surface(load_grid(variant)[0])
    rng = np.random.default_rng(0)
    cloud = truth[rng.choice(len(truth), int(len(truth) * KEEP), replace=False)]
    cloud = cloud + rng.normal(0, NOISE_M, cloud.shape)
    t, tracked = read_timed(variant / "motion_tracker.csv")
    if pose == "bias":
        cloud = cloud + POSE_BIAS_M * np.ones(3) / np.sqrt(3)
    elif pose == "estimated":
        # Camera pose fitted so the burr it sees lands on the tracked tip.
        seen = tips(read_timed(gt / "motion_true.csv")[1], pivot)
        seen = seen + rng.normal(0, TIP_NOISE_M, seen.shape)
        R, shift = kabsch(seen, tips(tracked, pivot))
        cloud = cloud @ R.T + shift
    R, shift = METHODS[method](cloud, twin)
    out = tracked.copy()
    rot = Rotation.from_matrix(R.T) * Rotation.from_quat(tracked[:, 3:])
    out[:, 3:] = rot.as_quat()
    out[:, :3] = (tips(tracked, pivot) - shift) @ R - rot.apply(pivot)
    moved = np.linalg.norm(tips(out, pivot) - tips(tracked, pivot), axis=1).mean()
    return t, out, float(moved * 1000)


def simulate(repo, work, name):
    """Run one baseline variant headless with the commands prepare_run records."""
    folder = work / "baseline" / name
    scripts = repo / "sim_data/scripts"
    subprocess.run(
        ["bash", scripts / "run_sim.sh", "baseline", work.name, "--variant", name,
         "--snapshots", "--prepare-only"], check=True, stdout=subprocess.DEVNULL)
    cmd = yaml.safe_load((folder / "meta.yaml").read_text())["commands"]
    procs = []

    def start(command, log):
        p = subprocess.Popen(["bash", "-c", command], stdout=open(folder / log, "w"),
                             stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
        return p

    def stop(p):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
                p.wait(20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass

    try:
        start(cmd["ambf"], "driver_ambf.log")
        time.sleep(15)
        start(cmd["recorder"], "recorder.log")
        time.sleep(8)
        start(cmd["publisher"], "publisher.log").wait(600)
        time.sleep(3)
    finally:
        for p in reversed(procs):
            stop(p)
    check = subprocess.run([sys.executable, scripts / "check_run.py", folder],
                           capture_output=True, text=True)
    (folder / "check.log").write_text(check.stdout + check.stderr)
    export = subprocess.run([sys.executable, scripts / "export_gt.py", folder],
                            capture_output=True, text=True)
    return check.returncode == 0, export.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="checkout used to run the sim")
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--source", default="fix01")
    ap.add_argument("--work", default="cmp01")
    ap.add_argument("--only", nargs="*", help="variant names, default all")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results/compare_options.csv")
    a = ap.parse_args()
    source, work = a.runs / a.source, a.runs / a.work
    if not work.exists():
        shutil.copytree(source, work, ignore=shutil.ignore_patterns("baseline", "bag", "camera_info"))
    (work / "baseline").mkdir(exist_ok=True)
    pivot_m = yaml.safe_load((source / "tf.yaml").read_text())
    pivot = np.array([pivot_m["TF marker_body-drill_tip"]["transformation"]["position"][k] for k in "xyz"])
    vol = Volume(source)
    truth = load_grid(source)
    names = a.only or sorted(p.name for p in (source / "baseline").iterdir() if p.name != "synthetic_E0b")
    near = np.min(np.linalg.norm(
        tips(read_timed(source / "motion_true.csv")[1], pivot)[:, None] - vol.world(np.array(sorted(truth[0])))[None],
        axis=2), axis=0)
    print(f"frame check: removed voxels within {near.max() * 1000:.2f} mm of the true tip path", flush=True)
    if near.max() > 3e-3:
        sys.exit("Volume and world frames disagree")
    rows = []

    def run(method, pose):
        for name in names:
            src = source / "baseline" / name
            label = f"{name}__{method}__{pose}"
            folder = work / "baseline" / label
            if not (folder / "gt/removed_voxels.npz").is_file():
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir()
                (folder / "sealed").mkdir()
                shutil.copy(src / "sealed/error_truth.yaml", folder / "sealed")
                settings = yaml.safe_load((src / "settings.yaml").read_text())
                settings.update(input=str(work / "motion_true.csv"), variant=label)
                t, poses, moved = correction(vol, source, src, method, pose, pivot)
                settings["tip_moved_mm"] = round(moved, 4)
                (folder / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
                write_poses(folder / "motion_tracker.csv", poses, t)
                ok, exported = simulate(a.repo, work, label)
            else:
                ok, exported = "PASS" in (folder / "check.log").read_text() and \
                    "FAIL" not in (folder / "check.log").read_text(), True
            before = compare_grids(truth, load_grid(src))["dice"]
            after = compare_grids(truth, load_grid(folder))["dice"] if exported else float("nan")
            rows.append({"variant": name, "method": method, "pose": pose, "dice_before": round(before, 4),
                         "dice_after": round(after, 4), "tip_moved_mm": yaml.safe_load((folder / "settings.yaml").read_text())["tip_moved_mm"],
                         "run_checks": "pass" if ok else "fail"})
            print(rows[-1], flush=True)
            a.out.parent.mkdir(exist_ok=True)
            with a.out.open("w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)

    for pose in ("true", "bias", "estimated"):
        for method in METHODS:
            run(method, pose)

    # A run where the drill stuck says nothing about the method, so compare only the
    # variants that passed their checks under both methods.
    for pose in ("true", "bias", "estimated"):
        ok = {m: {r["variant"]: r for r in rows if r["method"] == m and r["pose"] == pose
                  and r["run_checks"] == "pass"} for m in METHODS}
        common = sorted(set.intersection(*(set(v) for v in ok.values())) - {"synthetic_E0"})
        before = np.mean([ok["translation"][n]["dice_before"] for n in common])
        print(f"{pose}: {len(common)} error variants, mean Dice before {before:.3f}")
        for m, v in ok.items():
            after = np.mean([v[n]["dice_after"] for n in common])
            worse = sum(v[n]["dice_after"] < v[n]["dice_before"] for n in common)
            print(f"  {m:12s} after {after:.3f}, worse than uncorrected in {worse}")
        e0 = {m: v.get("synthetic_E0", {}).get("dice_after") for m, v in ok.items()}
        print(f"  no-error case after correction: {e0}")


if __name__ == "__main__":
    main()
