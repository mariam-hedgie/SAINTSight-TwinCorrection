#!/usr/bin/env python3
"""Prepare immutable inputs for one simulated run. No ROS imports."""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim.charuco import build_board, calibration_view, camera_pose_from_cpf
from saintsim.landmarks import xyz
from saintsim.paths import PHANTOM, REPO, SAINT, SIM, external
from saintsim.poses_csv import clip, read_timed, write_poses
from saintsim.rig import write_rig

SCRIPTS = SIM / "scripts"
CONFIG = SIM / "config"
SETTLE_S = 3.0  # hold at the first pose before a drilling run starts


def read(path):
    return yaml.safe_load(path.read_text())


def ident(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Use a simple run or variant name")
    return value


def version(path):
    git = ["git", "--no-optional-locks", "-C", str(path)]
    rev = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return {"commit": rev, "dirty": bool(subprocess.check_output([*git, "status", "--porcelain"]))}


def prepare(a):
    mode = a.mode
    calib = mode == "calib"
    baseline = mode == "baseline"
    root = external(os.environ["SIM_OUT"])
    parent = external(root / ("calib" if calib else "runs") / a.run_id)
    folder = external(parent / "baseline" / a.variant) if baseline else parent
    if not folder.is_relative_to(root) or (folder.exists() and not baseline):
        raise ValueError(f"Choose a new run ID outside existing runs: {folder}")
    if baseline:
        if not folder.is_dir() or any(
            p.name not in {"settings.yaml", "sealed", "motion_tracker.csv"} or p.is_symlink()
            for p in folder.iterdir()
        ):
            raise ValueError("Expected a fresh baseline variant from apply_tracker_error.py")
        if not (folder / "sealed/error_truth.yaml").is_file():
            raise ValueError("Missing variant truth log")
        settings = read(folder / "settings.yaml")
        if (
            Path(settings["input"]) != (parent / "motion_true.csv")
            or read(parent / "meta.yaml")["mode"] != "gt"
        ):
            raise ValueError("Wrong source run for baseline")
        t, poses = read_timed(folder / "motion_tracker.csv")
        if not np.array_equal(t, read_timed(parent / "motion_true.csv")[0]):
            raise ValueError("B timestamps differ from A")
    if mode == "gt":
        if a.motion is None:
            raise ValueError("gt requires a motion CSV")
        t, poses = clip(*read_timed(a.motion), a.start, a.duration)
    elif a.motion or a.start or a.duration is not None:
        raise ValueError("Only clip the input to gt")
    if calib and a.snapshots:
        raise ValueError("Snapshots apply to drilling runs")
    indices = [int(x) for x in a.indices.split(",")]
    launch = read(SAINT / "launch.yaml")["multibody configs"]
    drill = read(SAINT / launch[indices[0]])
    phantom = SAINT / launch[indices[1]]
    target = drill["BODY drill_body_4mm"]
    topics = read(CONFIG / "topics.yaml")
    info = [] if baseline else list(topics["camera_info"].values())
    main = [] if baseline else list(topics["images"].values())
    main.extend(
        [topics["board_pose"]]
        if calib
        else [topics[key] for key in ("drill_pose", "voxels_removed", "volume_info")]
    )
    if any("CameraInfo" in topic or topic in info for topic in main):
        raise ValueError("CameraInfo belongs only in the separate bag")
    cpf = Path(os.getenv("CPF", CONFIG / "microscope_view.yaml")).resolve()
    distance = camera_pose_from_cpf(cpf)[3]
    tf = read(
        CONFIG / "tf_calib.yaml"
        if calib
        else Path(os.getenv("DRILL_TF", PHANTOM / "motions/tf_config.yaml"))
    )
    if not calib:
        tf["TF drill_tip-drill_body"]["child"] = target["name"]
        if tf["TF world-atracsys_drill_marker"]["rostopic name"] != topics["drill_pose"]:
            raise ValueError("TF marker topic and recorder disagree")
        pivot = xyz(tf["TF marker_body-drill_tip"]["transformation"]["position"])
        tips = poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(pivot)
        jumps = np.linalg.norm(np.diff(tips, axis=0), axis=1) * 1000
        if len(jumps) and jumps.max() > a.burr_diameter_mm:
            print(
                f"WARNING: tip jumps {jumps.max():.3f} mm after row {jumps.argmax()} (zero-based)",
                file=sys.stderr,
            )
        if baseline and tf != read(parent / "tf.yaml"):
            raise ValueError("A and B must use the same nominal calibration")
        if baseline:
            original = read(parent / "meta.yaml")
            for key, value in (
                ("launch_indices", indices),
                ("burr_diameter_mm", a.burr_diameter_mm),
                ("voxel_removal_threshold", a.voxel_removal_threshold),
            ):
                if value != original[key]:
                    raise ValueError(f"Baseline differs from GT in {key}")
            if read(cpf) != read(parent / "camera.yaml"):
                raise ValueError("Baseline differs from GT in camera pose")
    meta = {
        "mode": mode,
        "run_id": a.run_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "launch_indices": indices,
        "drill_body": target["name"],
        "mesh": target["mesh"],
        "burr_diameter_mm": a.burr_diameter_mm,
        "voxel_removal_threshold": a.voxel_removal_threshold,
        "use_sim_time": False,
        "working_distance_m": distance,
        "cpf": str(cpf),
        "phantom": str(phantom),
        "snapshots": a.snapshots,
        "topics": main,
        "camera_info_topics": info,
        "commits": {
            p.name: version(p)
            for p in [REPO, SAINT, SAINT.parents[1] / "ambf", SAINT.parent / "ambf_tf_plugin"]
        },
    }
    if baseline:
        meta.update(variant=a.variant, settings=settings)
    else:
        folder.mkdir(parents=True, exist_ok=False)
    (folder / "tf.yaml").write_text(yaml.safe_dump(tf, sort_keys=False))
    if not calib:
        shutil.copyfile(cpf, folder / "camera.yaml")
    shutil.copyfile(CONFIG / "topics.yaml", folder / "topics.yaml")
    adfs = []
    if not baseline:
        rig = read(CONFIG / "rig.yaml")
        meta["publish_interval"] = rig["publish_interval"]
        adfs.append(str(folder / "rig.yaml"))
        write_rig(CONFIG / "rig.yaml", folder / "rig.yaml", folder / "sealed/camera_truth.yaml")
    pub = ["python3", SCRIPTS / "publish_poses.py"]
    if calib:
        board = read(CONFIG / "charuco.yaml")
        meta["calibration_lift_m"] = board["calib_sequence"]["rig_lift_m"]
        calibration_view(cpf, folder / "camera.yaml", meta["calibration_lift_m"])
        build_board(folder / "board", folder / "camera.yaml", phantom, rig, board)
        adfs.append(str(folder / "board/charuco_board.yaml"))
        shutil.copyfile(CONFIG / "charuco.yaml", folder / "charuco.yaml")
        pub.extend(
            [
                folder / "board/calib_poses.csv",
                "--topic",
                topics["board_pose"],
                "--frame-id",
                "world",
                "--hold",
                board["calib_sequence"]["hold_s"],
            ]
        )
    else:
        if not baseline:
            write_poses(folder / "motion_true.csv", poses, t)
            meta.update(input=str(a.motion.resolve()), start_s=a.start, duration_s=a.duration)
        meta.update(samples=len(t), max_tip_step_mm=float(jumps.max(initial=0)))
        pub.extend(
            [
                folder / ("motion_tracker.csv" if baseline else "motion_true.csv"),
                "--topic",
                topics["drill_pose"],
                "--frame-id",
                "world",
                "--settle",
                SETTLE_S,
            ]
        )
        meta["settle_s"] = SETTLE_S
        if a.snapshots:
            pub.extend(["--snapshots", folder])
        (folder / "qos.yaml").write_text(
            yaml.safe_dump(
                {
                    topics["volume_info"]: {
                        "durability": "transient_local",
                        "history": "keep_last",
                        "depth": 1,
                        "reliability": "reliable",
                    }
                }
            )
        )
    ambf = [
        "ambf_simulator",
        "--launch_file",
        "launch.yaml",
        "-l",
        a.indices,
        "--mute",
        "true",
        "--nt",
        1,
        "--tf_list",
        folder / "tf.yaml",
        "--cpf",
        folder / "camera.yaml",
        "--burr_diameter_mm",
        a.burr_diameter_mm,
        "--voxel_removal_threshold",
        a.voxel_removal_threshold,
        "--physics_log",
        folder / "physics_log.csv",
    ]
    if adfs:
        ambf.extend(["-a", ",".join(adfs)])

    def shell(parts):
        return shlex.join(map(str, parts))

    record = ["ros2", "bag", "record", "-s", "mcap", "-o", folder / "bag"]
    if not calib:
        record.extend(["--qos-profile-overrides-path", folder / "qos.yaml"])
    recorder = shell(record + main)
    if info:
        separate = shell(
            ["ros2", "bag", "record", "-s", "mcap", "-o", folder / "sealed/camera_info", *info]
        )
        recorder = shell(["python3", SCRIPTS / "record_pair.py", separate, recorder])
    meta["commands"] = {
        "ambf": shell(["cd", SAINT])
        + " && "
        + shell(ambf)
        + " 2>&1 | "
        + shell(["tee", folder / "ambf.log"]),
        "recorder": recorder,
        "publisher": shell(pub),
    }
    (folder / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    print(folder)
    return meta["commands"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["gt", "calib", "baseline"])
    ap.add_argument("run_id", type=ident)
    ap.add_argument("motion", type=Path, nargs="?")
    ap.add_argument("--variant", type=ident, default="default")
    ap.add_argument("--indices", required=True)
    ap.add_argument("--burr_diameter_mm", type=float, required=True)
    ap.add_argument("--voxel_removal_threshold", type=int, required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--snapshots", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    session = "sim_" + a.mode
    if (
        not a.prepare_only
        and subprocess.run(
            ["tmux", "has-session", "-t", "=" + session], capture_output=True, check=False
        ).returncode
        == 0
    ):
        ap.error(f"{session} is already running")
    commands = prepare(a)
    if a.prepare_only:
        return

    def pane(args):
        return subprocess.check_output(
            ["tmux", *args, "-P", "-F", "#{pane_id}", "-c", str(REPO), "bash"], text=True
        ).strip()

    top = pane(["new-session", "-d", "-s", session])
    left = pane(["split-window", "-v", "-t", top])
    right = pane(["split-window", "-h", "-t", left])
    for target, cmd in zip([top, left, right], commands.values()):
        line = "source " + shlex.quote(str(REPO / "scripts/env.sh")) + " && " + cmd
        subprocess.run(["tmux", "send-keys", "-t", target, "-l", line], check=True)
    subprocess.run(["tmux", "select-pane", "-t", top], check=True)
    subprocess.run(
        ["tmux", "switch-client" if os.getenv("TMUX") else "attach", "-t", session], check=True
    )


if __name__ == "__main__":
    main()
