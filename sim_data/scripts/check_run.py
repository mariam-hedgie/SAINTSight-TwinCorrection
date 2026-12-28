#!/usr/bin/env python3
"""Check one gt, baseline variant or calibration run. Exit 1 for failed checks."""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.bag import read_messages
from saintsim.checks import camera_matches, check


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument(
        "--camera-only",
        action="store_true",
        help="Gate the first GT run before exporting or scoring",
    )
    ap.add_argument("--prediction", nargs=3, type=int, metavar=("I", "J", "K"))
    args = ap.parse_args()
    folder = args.run_dir
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    topics = yaml.safe_load((folder / "topics.yaml").read_text())
    if args.camera_only and not meta["camera_info_topics"]:
        ap.error("No camera topics in this run")
    if meta["camera_info_topics"]:
        info = folder / "sealed/camera_info"
        truth = yaml.safe_load((folder / "sealed/camera_truth.yaml").read_text())
        sides = {name: key for key, name in topics["camera_info"].items()}
        found = set()
        reported = set()
        ok = True
        if info.is_dir():
            for name, msg, _ in read_messages(info):
                found.add(name)
                if name in sides and name not in reported:
                    print(sides[name], "cx", msg.k[2], "cy", msg.k[5])
                    reported.add(name)
                if name not in sides or not camera_matches(msg, truth, sides[name]):
                    ok = False
        ok = ok and found == set(meta["camera_info_topics"])
        print("PASS" if ok else "FAIL", "separate CameraInfo topics, size and K", sorted(found))
        if not ok or args.camera_only:
            return int(not ok)
    passed = check(folder, meta["mode"], topics, read_messages(folder / "bag"))
    if args.prediction is not None:
        from saintsim.figures import spot_plot
        from saintsim.paths import external

        hit = spot_plot(external(folder / "gt"), folder, args.prediction)
        print("PASS" if hit else "FAIL", "predicted index belongs to the removed set")
        passed = passed and hit
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
