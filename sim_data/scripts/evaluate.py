#!/usr/bin/env python3
"""Score a run: baseline (run B) and, if given, the corrected twin, against GT (run A).
Also scores a calibration against the sealed truth if --calib is given.

  python3 sim_data/scripts/evaluate.py <run_dir> [--corrected corrected.npz] [--calib my_calib.yaml]

Only this script reads sealed/. Metrics come from your_parts/metrics.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from your_parts.metrics import compare  # noqa: E402


def load_removed(npz: Path):
    d = np.load(npz)
    uniq = np.unique(d["indices"], axis=0)
    size = d["volume_dims"] / d["volume_count"]
    return -d["volume_dims"] / 2 + (uniq + 0.5) * size, size


def calib_error(est: dict, truth: dict) -> dict:
    """Plain parameter differences: focal, principal point, baseline, stereo rotation."""
    Ke, Kt = np.array(est["K_left"]), np.array(truth["K_left"])
    Te, Tt = np.array(est["T"]).ravel(), np.array(truth["T"]).ravel()
    Re, Rt = np.array(est["R"]), np.array(truth["R"])
    cos = np.clip((np.trace(Re.T @ Rt) - 1) / 2, -1, 1)
    return {
        "focal_rel_err_left": float(abs(Ke[0, 0] - Kt[0, 0]) / Kt[0, 0]),
        "principal_point_err_px_left": float(np.hypot(Ke[0, 2] - Kt[0, 2], Ke[1, 2] - Kt[1, 2])),
        "baseline_err_m": float(abs(np.linalg.norm(Te) - np.linalg.norm(Tt))),
        "stereo_rot_err_deg": float(np.degrees(np.arccos(cos))),
    }


ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("--corrected", type=Path, help="npz with 'points_phantom' (M, 3)")
ap.add_argument("--calib", type=Path, help="your calibration yaml (same keys as camera_truth)")
a = ap.parse_args()

gt, vsize = load_removed(a.run_dir / "gt/removed_voxels.npz")
report = {"run": a.run_dir.name, "gt_voxels": int(len(gt))}
base_npz = a.run_dir / "baseline/removed_voxels.npz"
if base_npz.exists():
    base, _ = load_removed(base_npz)
    report["baseline"] = compare(base, gt, vsize)
if a.corrected:
    report["corrected"] = compare(np.load(a.corrected)["points_phantom"], gt, vsize)
if a.calib:
    truth = yaml.safe_load((a.run_dir / "sealed/camera_truth.yaml").read_text())
    report["calibration"] = calib_error(yaml.safe_load(a.calib.read_text()), truth)

print(json.dumps(report, indent=2))
(a.run_dir / "eval.json").write_text(json.dumps(report, indent=2))
