"""Write fresh synthetic variant configs and print manual commands. Never start the simulator."""

import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.experiments import plans
from saintsim.paths import PHANTOM, SIM, external
from scripts.prepare_run import ident


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=external)
    ap.add_argument("--run-id", required=True, type=ident)
    ap.add_argument("--spec", type=Path, default=SIM / "config/experiments.yaml")
    ap.add_argument("--experiment", type=int, choices=range(1, 5))
    a = ap.parse_args()
    gt = external(Path(os.getenv("SIM_OUT", Path.home() / "saint_runs/sim")) / "runs" / a.run_id)
    configs = list(plans(a.spec))
    a.output.mkdir(parents=True, exist_ok=False)
    s = SIM / "scripts"

    def command(*parts):
        print(shlex.join(map(str, parts)))

    clip = configs[0][1]["experiment"]["clip"]
    print("# Shared GT once. Check CameraInfo first. Skip this launch if the GT already exists.")
    command(
        "bash",
        s / "run_sim.sh",
        "gt",
        a.run_id,
        PHANTOM / "motions/atracsys_touching_surface.csv",
        "--start",
        clip["start_s"],
        "--duration",
        clip["duration_s"],
        "--snapshots",
    )
    command("python3", s / "check_run.py", gt, "--camera-only")
    command("python3", s / "export_gt.py", gt)
    command("python3", s / "check_run.py", gt)
    for name, cfg in configs:
        meta = cfg["experiment"]
        if a.experiment and meta["number"] != a.experiment:
            continue
        ident(name)
        path = a.output / (name + ".yaml")
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        folder = gt / "baseline" / name
        when = "week 1" if meta["number"] == 1 else "later sweep"
        print(f"\n# {when} | {name} {meta['freeplay_status']}")
        command(
            "python3",
            s / "apply_tracker_error.py",
            gt / "motion_true.csv",
            folder / "motion_tracker.csv",
            "--config",
            path,
        )
        command("bash", s / "run_sim.sh", "baseline", a.run_id, "--variant", name, "--snapshots")
        command("python3", s / "export_gt.py", folder)
        command("python3", s / "check_run.py", folder)


if __name__ == "__main__":
    main()
