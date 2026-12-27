"""Walk selected Experiment 1 variants after a successful manual E0. Each tmux session is interactive."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.paths import SIM, external
from scripts.prepare_run import ident


def run(root, run_id, configs, names):
    gt = external(root / "runs" / ident(run_id))
    control = gt / "baseline/synthetic_E0"
    if not (control / "gt/removed_voxels.npz").is_file():
        raise ValueError("Export and check E0 by hand first")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate variants")
    tasks = []
    for name in names:
        cfg = configs / (ident(name) + ".yaml")
        info = yaml.safe_load(cfg.read_text())["experiment"]
        if info["number"] != 1 or info["id"] == "E0" or info["variant"] != name:
            raise ValueError("Select only generated E1–E7 variants")
        folder = external(gt / "baseline" / name)
        if folder.exists():
            raise FileExistsError(folder)
        tasks.append((name, cfg, folder))
    scripts = SIM / "scripts"

    def call(script, *args):
        subprocess.run([sys.executable, scripts / script, *args], check=True)

    call("check_run.py", gt)
    call("check_run.py", control)
    for name, cfg, folder in tasks:
        folder.mkdir(exist_ok=False)
        call(
            "apply_tracker_error.py",
            gt / "motion_true.csv",
            folder / "motion_tracker.csv",
            "--config",
            cfg,
        )
        subprocess.run(
            ["bash", scripts / "run_sim.sh", "baseline", run_id, "--variant", name, "--snapshots"],
            check=True,
        )
        call("check_run.py", folder)
        call("export_gt.py", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=ident)
    parser.add_argument("configs", type=Path)
    parser.add_argument("variants", nargs="+", type=ident)
    args = parser.parse_args()
    run(Path(os.environ["SIM_OUT"]), args.run_id, args.configs, args.variants)
