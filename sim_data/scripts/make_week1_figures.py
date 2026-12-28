#!/usr/bin/env python3
"""Build the week 1 figures and numbers.csv from exported run folders."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.figures import make_figures

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("out_dir", type=Path)
for name in ["gt", "repeat", "calib", "spot"]:
    ap.add_argument("--" + name, required=True, type=Path)
ap.add_argument("--prediction", nargs=3, type=int, required=True, metavar=("I", "J", "K"))
ap.add_argument("--variant", help="Baseline for the overlap figure, normally combined")
args = ap.parse_args()
make_figures(
    args.out_dir, args.gt, args.repeat, args.calib, args.spot, args.prediction, args.variant
)
