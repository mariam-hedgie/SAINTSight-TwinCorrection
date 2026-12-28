#!/usr/bin/env python3
"""Write elapsed-time matched W marker body poses and a separate sealed draw log."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.experiments import PROVISIONAL
from saintsim.landmarks import load_landmarks, xyz
from saintsim.paths import PHANTOM, SIM, external
from saintsim.poses_csv import clip, read_timed, validate, write_poses
from twin_correction.tracker_error import perturb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("true_csv", type=Path)
    ap.add_argument("out_csv", type=external)
    ap.add_argument("--config", type=Path, default=SIM / "config/tracker_error.yaml")
    ap.add_argument("--landmarks", type=Path, default=PHANTOM)
    ap.add_argument("--seed", type=int)
    ap.add_argument(
        "--tf-config", type=Path, help="Nominal marker-to-tip transform for another motion"
    )
    ap.add_argument("--pivot-offset-mm", type=float, nargs=3, metavar=("X", "Y", "Z"))
    a = ap.parse_args()
    folder = a.out_csv.parent
    truth = external(folder / "sealed/error_truth.yaml")
    settings = folder / "settings.yaml"
    if any(
        p.exists()
        for p in (a.out_csv, truth.parent, settings, folder / "meta.yaml", folder / "bag")
    ):
        ap.error("Use a fresh output variant")
    cfg = yaml.safe_load(a.config.read_text())
    experiment = cfg.pop("experiment", {})
    if experiment and (
        a.pivot_offset_mm is not None or a.seed is not None or a.tf_config or a.landmarks != PHANTOM
    ):
        ap.error("Edit the experiment spec instead of overriding a planned run")
    if a.pivot_offset_mm is not None:
        cfg["pivot"].update(enabled=True, offset_mm=a.pivot_offset_mm)
    t, poses = read_timed(a.true_csv)
    if experiment:
        window = experiment["clip"]
        ref_t, ref_p = clip(
            *read_timed(PHANTOM / "motions/atracsys_touching_surface.csv"),
            start=window["start_s"],
            duration=window["duration_s"],
        )
        if not np.array_equal(t, ref_t) or not np.array_equal(poses, ref_p):
            ap.error("Planned run requires the identical phantom01 GT clip")
    root_seed = experiment.get("root_seed", a.seed or 0)
    tf_path = a.tf_config or a.true_csv.parent / "tf.yaml"
    if not tf_path.exists() and not a.tf_config:
        tf_path = PHANTOM / "motions/tf_config.yaml"
    tf = yaml.safe_load(tf_path.read_text())
    pivot = xyz(tf["TF marker_body-drill_tip"]["transformation"]["position"])
    if experiment and pivot != cfg["freeplay"]["pivot_marker_m"]:
        ap.error("The run pivot does not match the plan's phantom01 transform")
    trace = {}
    reg = cfg["registration"]
    model_cfg = dict(cfg, trace=trace)
    if reg["enabled"]:
        model_cfg["registration"] = dict(
            reg, points=load_landmarks(a.landmarks, reg["ids"], reg["attempt"])
        )
    out = perturb(t - t[0], poses, np.random.default_rng(root_seed), model_cfg)
    validate(t, out)
    if np.any((out[1:, 3:] * out[:-1, 3:]).sum(1) < 0):
        raise ValueError("Adjacent quaternion sign reversal")
    # The physical camera sees pivot/freeplay effects only. Save the drill pose
    # before the virtual registration transform, for independent scoring only.
    before = poses.copy()
    rotation = Rotation.from_quat(poses[:, 3:])
    before[:, :3] += rotation.apply(trace.get("offset_marker_m", [0.0, 0.0, 0.0]))
    before[:, :3] += np.asarray(trace.get("freeplay_w_m", 0.0))
    reference = poses[:, :3] + rotation.apply(pivot)
    tracker = out[:, :3] + Rotation.from_quat(out[:, 3:]).apply(pivot)
    site = reference[len(t) // 2]
    delta = np.asarray(trace.get("registration_w", np.eye(4)))
    truth.parent.mkdir(parents=True, exist_ok=False)
    write_poses(truth.parent / "pre_registration.csv", before, t)
    write_poses(a.out_csv, out, t)
    enabled = [k for k, v in cfg.items() if v["enabled"]]
    meta = {
        "seed": root_seed,
        "experiment": experiment,
        "kind": "synthetic",
        "freeplay_status": PROVISIONAL if "freeplay" in enabled else "",
        "mean_tip_shift_mm": float(1000 * np.linalg.norm(tracker - reference, axis=1).mean()),
        "registration_site_mm": float(
            1000 * np.linalg.norm(delta[:3, :3] @ site + delta[:3, 3] - site)
        ),
        "site_index": len(t) // 2,
        "tf_config": str(tf_path.resolve()),
        "sources": enabled,
        "config": cfg,
        "input": str(a.true_csv.resolve()),
        "landmarks": str(a.landmarks),
    }
    settings.write_text(yaml.safe_dump({"input": meta["input"]}))
    truth.write_text(yaml.safe_dump(dict(meta, draws=trace)))
    print(a.out_csv)


if __name__ == "__main__":
    main()
