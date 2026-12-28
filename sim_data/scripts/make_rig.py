#!/usr/bin/env python3
"""config/rig.yaml -> adf/microscope_stereo.yaml + sealed camera truth.

python3 sim_data/scripts/make_rig.py --adf-out ../data/rig.yaml --truth-out ../data/runs/<run_id>/sealed/camera_truth.yaml
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from saintsim.paths import external
from saintsim.rig import write_rig

ap = argparse.ArgumentParser()
ap.add_argument("--rig", type=Path, default=HERE / "config/rig.yaml")
ap.add_argument("--adf-out", type=Path, required=True)
ap.add_argument("--truth-out", type=Path, required=True)
a = ap.parse_args()
write_rig(a.rig, external(a.adf_out), external(a.truth_out))
print(f"wrote {a.adf_out}\nwrote {a.truth_out} (sealed)")
