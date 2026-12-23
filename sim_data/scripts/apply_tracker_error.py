#!/usr/bin/env python3
"""Write elapsed-time matched W marker body poses and a separate sealed draw log."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.landmarks import load_landmarks
from saintsim.paths import PHANTOM, SIM, external
from saintsim.poses_csv import read_timed, validate, write_poses
from your_parts.tracker_error import perturb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("true_csv", type=Path)
    ap.add_argument("out_csv", type=external)
    ap.add_argument("--config", type=Path, default=SIM / "config/tracker_error.yaml")
    ap.add_argument("--landmarks", type=Path, default=PHANTOM)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pivot-offset-mm", type=float, nargs=3, metavar=("X", "Y", "Z"))
    a = ap.parse_args()
    folder = a.out_csv.parent
    truth = external(folder / "sealed/error_truth.yaml")
    settings = folder / "settings.yaml"
    if any(p.exists() for p in (a.out_csv, truth, settings, folder / "meta.yaml", folder / "bag")):
        ap.error("Use a fresh output variant")
    cfg = yaml.safe_load(a.config.read_text())
    if a.pivot_offset_mm is not None:
        cfg["pivot"].update(enabled=True, offset_mm=a.pivot_offset_mm)
    t, poses = read_timed(a.true_csv)
    trace = {}
    reg = cfg["registration"]
    model_cfg = dict(cfg, trace=trace)
    if reg["enabled"]:
        model_cfg["registration"] = dict(
            reg, points=load_landmarks(a.landmarks, reg["ids"], reg["attempt"])
        )
    out = perturb(t - t[0], poses, np.random.default_rng(a.seed), model_cfg)
    validate(t, out)
    if np.any((out[1:, 3:] * out[:-1, 3:]).sum(1) < 0):
        raise ValueError("Adjacent quaternion sign reversal")
    truth.parent.mkdir(parents=True, exist_ok=True)
    write_poses(a.out_csv, out, t)
    enabled = [k for k, v in cfg.items() if v["enabled"]]
    meta = {
        "seed": a.seed,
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
