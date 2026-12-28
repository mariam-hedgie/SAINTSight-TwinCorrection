"""Smoke tests for the real CLI parsers with external outputs and stand-in ROS transports."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import yaml
from saintsim.poses_csv import read_timed, write_poses

S = Path(__file__).resolve().parents[1] / "scripts"


def invoke(monkeypatch, name, *args):
    path = S / (name + ".py")
    monkeypatch.setattr(sys, "argv", [str(path), *map(str, args)])
    runpy.run_path(str(path), run_name="__main__")


def test_commands(tmp_path, monkeypatch, phantom):
    monkeypatch.setenv("SIM_OUT", str(tmp_path))
    monkeypatch.delenv("CPF", raising=False)
    monkeypatch.delenv("DRILL_TF", raising=False)
    motion = tmp_path / "line.csv"
    invoke(
        monkeypatch,
        "make_motion",
        "line",
        "--tf-config",
        phantom / "motions/tf_config.yaml",
        "--entry",
        0.1,
        0.2,
        1.5,
        "--out",
        motion,
    )
    invoke(
        monkeypatch,
        "make_rig",
        "--adf-out",
        tmp_path / "rig.yaml",
        "--truth-out",
        tmp_path / "sealed/camera_truth.yaml",
    )
    invoke(
        monkeypatch,
        "make_charuco",
        "--cpf",
        phantom.parent / "main_camera_info.yaml",
        "--out-dir",
        tmp_path / "board",
    )
    flags = [
        "--indices",
        "10,13",
        "--burr_diameter_mm",
        3.6,
        "--voxel_removal_threshold",
        60,
        "--prepare-only",
    ]
    invoke(
        monkeypatch,
        "prepare_run",
        "gt",
        "line",
        motion,
        "--start",
        0.01,
        "--duration",
        0.05,
        "--snapshots",
        *flags,
    )
    invoke(monkeypatch, "prepare_run", "calib", "board", *flags)
    first = tmp_path / "runs/line"
    variant = first / "baseline/control"
    invoke(
        monkeypatch,
        "apply_tracker_error",
        first / "motion_true.csv",
        variant / "motion_tracker.csv",
    )
    invoke(monkeypatch, "prepare_run", "baseline", "line", "--variant", "control", *flags)
    assert read_timed(variant / "motion_tracker.csv")[0][0] == 0.01
    assert "config" not in yaml.safe_load((variant / "settings.yaml").read_text())
    assert (tmp_path / "calib/board/board/charuco_board.obj").is_file()


def test_publisher_order(tmp_path, monkeypatch):
    from scripts import publish_poses as publisher

    calls = []

    def request(req):
        folder = Path(req.output_dir)
        calls.append(folder.name)
        folder.mkdir()
        (folder / "plane000.png").touch()
        return Obj(result=lambda: Obj(success=True, num_slices=1, message="saved"))

    def send(msg):
        calls.append(msg.pose.position.x)

    node = Obj(
        create_client=lambda *a: Obj(wait_for_service=lambda **kw: True, call_async=request),
        create_publisher=lambda *a: Obj(get_subscription_count=lambda: 1, publish=send),
        get_clock=lambda: Obj(now=lambda: Obj(to_msg=lambda: 1)),
        destroy_node=lambda: None,
    )
    ros = Obj(
        init=lambda **kw: None,
        create_node=lambda name: node,
        ok=lambda: True,
        shutdown=lambda: None,
        spin_until_future_complete=lambda *args, **kwargs: None,
    )

    def pose():
        return Obj(header=Obj(), pose=Obj(position=Obj(), orientation=Obj()))

    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", Obj(PoseStamped=pose))
    monkeypatch.setitem(sys.modules, "rclpy", ros)
    monkeypatch.setitem(
        sys.modules, "volumetric_drilling_msgs.srv", Obj(SaveVolume=Obj(Request=Obj))
    )
    monkeypatch.setattr(publisher.time, "sleep", lambda _: None)
    csv = tmp_path / "poses.csv"
    write_poses(csv, np.array([[1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 0, 1]]), [1.0, 1.013])
    monkeypatch.setattr(sys, "argv", ["publish_poses.py", str(csv), "--snapshots", str(tmp_path)])
    publisher.main()
    assert calls == ["before", 1.0, 2.0, "after"]

    calls.clear()
    second = tmp_path / "settle"
    second.mkdir()
    argv = ["publish_poses.py", str(csv), "--snapshots", str(second), "--settle", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    publisher.main()
    assert calls == [1.0, "before", 1.0, 2.0, "after"]
