#!/usr/bin/env python3
"""Score a run: baseline (run B) and, if given, the corrected twin, against GT (run A).
Also scores a calibration against the sealed truth if --calib is given.

  python3 sim_data/scripts/evaluate.py <run_dir> [--corrected corrected.npz] [--calib my_calib.yaml]

Report removed-bone Dice and surface HD95 in mm for each baseline.
HD95 is null for an empty prediction. Corrected metrics are a later stage.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim.scoring import compare_grids, labels, load_grid, truth, variants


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--corrected", type=Path, help="Reserved for later correction metrics")
    ap.add_argument(
        "--calib", type=Path, help="Calibration yaml with the same keys as camera_truth"
    )
    args = ap.parse_args()
    folder = args.run_dir
    paths = variants(folder)
    ref = load_grid(folder)
    report = {"run": folder.name, "gt_voxels": len(ref[0]), "baseline": {}}
    for path in paths:
        metrics = compare_grids(ref, load_grid(path))
        if np.isnan(metrics["hd95_mm"]):
            metrics["hd95_mm"] = None  # JSON has no NaN literal.
        report["baseline"][path.name] = {**labels(truth(path)), **metrics}
    if args.corrected:
        from twin_correction.metrics import compare

        indices, count, mm = ref
        points = (np.asarray(sorted(indices)) + 0.5 - count / 2) * mm / 1000
        with np.load(args.corrected) as data:
            report["corrected"] = compare(data["points_phantom"], points, mm / 1000)
    if args.calib:
        camera = yaml.safe_load((folder / "sealed/camera_truth.yaml").read_text())
        report["calibration"] = calib_error(yaml.safe_load(args.calib.read_text()), camera)
    text = json.dumps(report, indent=2)
    print(text)
    (folder / "eval.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
