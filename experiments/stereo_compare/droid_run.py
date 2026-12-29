#!/usr/bin/env python3
"""First run of DROID-SLAM (stereo mode) on a rendered sequence with known camera motion.

  ~/droid_venv/bin/python droid_run.py --droid-dir ~/droid_build --weights ~/droid_weights/droid.pth

DROID's stereo mode assumes one set of intrinsics for both eyes and a baseline of 0.1 units.
The C2 pair's principal points differ by 492 px, so both images are cropped to make them
equal, and translations are scaled by baseline / 0.1.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import render as R

HERE = Path(__file__).resolve().parent
SHIFT = int(round(R.DOFFS))                       # 492 px
WIDTH = R.W - SHIFT


def trajectory(n):
    """One loop: 8 mm sideways circle with a 3 mm change in distance, mm."""
    a = 2 * np.pi * np.arange(n) / n
    return np.stack([8 * np.sin(a), 8 * (1 - np.cos(a)), 3 * np.sin(2 * a)], axis=1)


def frames(path, size):
    h, w = size
    for i, cam in enumerate(path):
        left, right, _ = R.pair(6.5, "y", camera=cam, noise_seed=i)
        pair = np.stack([cv2.resize(left[:, :WIDTH], (w, h), interpolation=cv2.INTER_AREA),
                         cv2.resize(right[:, SHIFT:], (w, h), interpolation=cv2.INTER_AREA)])
        yield i, torch.from_numpy(pair).permute(0, 3, 1, 2).float()


def align(est, true):
    """Rigid (no scale) fit of est onto true; returns the aligned estimate."""
    a, b = est - est.mean(0), true - true.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return a @ u @ d @ vt + true.mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--out", default=str(HERE / "results" / "droid.txt"))
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.droid_dir).expanduser() / "droid_slam"))
    from droid import Droid

    size = (384, 512)                              # DROID's usual input area
    sx, sy = size[1] / WIDTH, size[0] / R.H
    intrinsics = torch.tensor([R.F * sx, R.F * sy, R.CX_L * sx, R.CY * sy])

    # The settings of DROID's own stereo evaluation (evaluation_scripts/test_euroc.py).
    opts = argparse.Namespace(
        weights=str(Path(a.weights).expanduser()), buffer=64, image_size=list(size), disable_vis=True,
        stereo=True, beta=0.3, filter_thresh=2.4, warmup=15, keyframe_thresh=3.0, frontend_thresh=17.5,
        frontend_window=20, frontend_radius=2, frontend_nms=1, backend_thresh=24.0, backend_radius=2,
        backend_nms=2, upsample=False, asynchronous=False, frontend_device="cuda", backend_device="cuda")
    torch.multiprocessing.set_start_method("spawn")
    path = trajectory(a.frames)
    images = list(frames(path, size))
    droid = Droid(opts)
    for t, image in images:
        droid.track(t, image, intrinsics=intrinsics)
    traj = droid.terminate([(t, image, intrinsics) for t, image in images])

    true = path - path[0]
    est = (traj[:, :3] - traj[0, :3]) * R.BASE / 0.1
    err = np.linalg.norm(est - true, axis=1)
    fitted = np.linalg.norm(align(est, true) - true, axis=1)
    still = np.linalg.norm(true, axis=1)           # error if the camera were assumed not to move
    lines = [f"{a.frames} frames, camera travels {np.linalg.norm(np.diff(true, axis=0), axis=1).sum():.1f} mm, "
             f"keyframes {droid.video.counter.value}",
             f"position error from the first frame: rms {np.sqrt((err**2).mean()):.3f} mm, max {err.max():.3f} mm",
             f"after rigid alignment: rms {np.sqrt((fitted**2).mean()):.3f} mm",
             f"for scale, assuming no motion at all would give rms {np.sqrt((still**2).mean()):.3f} mm",
             f"path extent, estimated vs true (mm): {np.round(np.ptp(est, axis=0), 2)} vs {np.round(np.ptp(true, axis=0), 2)}",
             f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"]
    print("\n".join(lines))
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
