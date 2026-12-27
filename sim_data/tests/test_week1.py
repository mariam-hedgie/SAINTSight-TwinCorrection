import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from saintsim import charuco
from saintsim import poses_csv as csv
from scipy.spatial.transform import Rotation

SIM = Path(__file__).resolve().parents[1]
S = SIM / "scripts"


def test_timed_and_legacy(tmp_path):
    file = tmp_path / "poses.csv"
    file.write_text("t,z,y,x,rw,ry,rx,rz\n5,3,2,1,1,0,0,0\n5.011,4,2,1,1,0,0,0\n")
    t, poses = csv.read_timed(file)
    np.testing.assert_array_equal(poses[0], [1, 2, 3, 0, 0, 0, 1])
    poses[1, 0] = np.pi
    csv.write_poses(file, poses, t)
    assert file.read_text().startswith("t,x,y,z,rx,ry,rz,rw")
    np.testing.assert_array_equal(csv.read_poses(file), poses)
    times, rows = csv.clip(t, poses, 0.01, 0.01)
    assert times.tolist() == [5.011] and len(rows) == 1
    for header in ["", "x,y,z,qx,qy,qz,qw\n", "x,y,z,rx,ry,rz,rw\n"]:
        file.write_text(header + "1,2,3,0,0,0,1\n")
        assert csv.read_timed(file)[0].tolist() == [0.0]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "1,2,3,0,0,0,0",
        "1,2,3,nan,0,0,1",
        "t,x,y,z,qx,qy,qz,qw\n1,1,2,3,0,0,0,1\n0,1,2,3,0,0,0,1",
    ],
)
def test_bad_csv(tmp_path, bad):
    file = tmp_path / "bad.csv"
    file.write_text(bad)
    with pytest.raises(ValueError):
        csv.read_timed(file)


def test_board_world_and_both_views(phantom):
    rig = yaml.safe_load((SIM / "config/rig.yaml").read_text())
    board = yaml.safe_load((SIM / "config/charuco.yaml").read_text())
    cpf = SIM / "config/microscope_view.yaml"
    poses = charuco.world_poses(cpf, phantom / "phantom01.yaml", rig, board)
    assert poses.shape == (40, 7)
    # Independent inverse chain using the pinned phantom, then a pinhole projection.
    body = Rotation.from_euler("xyz", [2.94536, 0.156835, 1.5834])
    vol = Rotation.from_euler("xyz", [np.pi, -6.47879915403049e-05, 0])
    p, f, u, _ = charuco.camera_pose_from_cpf(cpf)
    for x in [-0.025, 0.025]:
        for y in [-0.0175, 0.0175]:
            W = poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply([x, y, 0])
            B = body.inv().apply(W - [0.201435, 0.0450273, 1.57541])
            V = vol.inv().apply(B - [0.062704595, -0.003980302, 0.056864112])
            xyz = (V - p) @ np.stack([np.cross(f, u), -u, f]).T
            assert np.all(xyz[:, 2] > 0)
            for base, cx in ((0, 857.738342), (0.0265083, 1349.889008)):
                uv = 9494.203794 * (xyz[:, :2] - [base, 0]) / xyz[:, 2:] + [cx, 617.200813]
                assert np.all((uv >= 0) & (uv < [1920, 1080]))


def test_launch_all_modes(tmp_path, saint, phantom):
    root = tmp_path / "outside repo"
    motion = phantom / "motions/atracsys_touching_surface.csv"

    def run(*args, ok=True):
        proc = subprocess.run(
            ["bash", S / "run_sim.sh", *args, "--prepare-only"],
            env=dict(os.environ, SIM_OUT=str(root), SAINT_DIR=str(saint)),
            capture_output=True,
            text=True,
            check=False,
        )
        assert (proc.returncode == 0) == ok, proc.stderr
        return proc.stdout

    gt = root / "runs/a"
    run("gt", "a", motion, "--duration", "0.1", "--snapshots")
    assert len(csv.read_poses(gt / "motion_true.csv")) == 10
    orig = (gt / "motion_true.csv").read_bytes()
    run("gt", "a", motion, ok=False)
    assert (gt / "motion_true.csv").read_bytes() == orig
    run("calib", "b")
    variant = gt / "baseline/off"
    subprocess.run(
        [
            sys.executable,
            S / "apply_tracker_error.py",
            gt / "motion_true.csv",
            variant / "motion_tracker.csv",
            "--seed",
            "45",
        ],
        check=True,
    )
    assert yaml.safe_load((variant / "sealed/error_truth.yaml").read_text())["seed"] == 45
    np.testing.assert_array_equal(
        csv.read_poses(variant / "motion_tracker.csv"), csv.read_poses(gt / "motion_true.csv")
    )
    run("baseline", "a", "--variant", "off", "--snapshots")
    run("baseline", "a", "--variant", "off", ok=False)
    for mode, path in [("gt", gt), ("calib", root / "calib/b"), ("baseline", variant)]:
        meta = yaml.safe_load((path / "meta.yaml").read_text())
        assert meta["mode"] == mode and meta["launch_indices"] == [10, 13]
        assert meta["burr_diameter_mm"] == 3.6 and meta["voxel_removal_threshold"] == 60
        assert not meta["use_sim_time"]
        assert not any("CameraInfo" in name for name in meta["topics"])
        assert "--burr_diameter_mm 3.6" in meta["commands"]["ambf"]
        assert "--voxel_removal_threshold 60" in meta["commands"]["ambf"]
        if mode != "baseline":
            assert len(meta["camera_info_topics"]) == 2
        if mode == "calib":
            assert meta["calibration_lift_m"] == 0.12
            assert meta["working_distance_m"] == pytest.approx(0.463, abs=1e-5)
        if mode != "calib":
            tf = yaml.safe_load((path / "tf.yaml").read_text())
            assert tf["TF drill_tip-drill_body"]["child"] == "drill_body_4mm"
            assert tf["TF marker_body-drill_tip"]["transformation"]["position"]["x"] == 0.125657
    assert (gt / "motion_true.csv").read_bytes() == orig
    run("gt", "../escape", motion, ok=False)


def test_external():
    from saintsim.paths import external

    with pytest.raises(ValueError):
        external(SIM / "foo.csv")


def test_all_off_and_independent_draws(phantom, monkeypatch):
    from saintsim.landmarks import load_landmarks
    from twin_correction import tracker_error as model

    t, p = csv.read_timed(phantom / "motions/atracsys_touching_surface.csv")
    cfg = yaml.safe_load((SIM / "config/tracker_error.yaml").read_text())
    original = p.copy()
    np.testing.assert_array_equal(model.perturb(t, p, np.random.default_rng(7), cfg), original)
    # Exercise only draw bookkeeping. Capture inputs before the research function runs.
    captured = []

    class DrawCaptured(Exception):
        pass

    def capture(x, y, noise):
        captured.append(noise)
        raise DrawCaptured

    monkeypatch.setattr(model, "registration_error", capture)
    cfg["registration"].update(enabled=True, points=load_landmarks(phantom), sigma_mm=0.5, count=3)
    for seed in [4, 4, 5]:
        cfg["registration"]["seed"] = seed
        with pytest.raises(DrawCaptured):
            model.perturb(t, p, np.random.default_rng(7), cfg)
    np.testing.assert_array_equal(captured[0], captured[1])
    assert np.count_nonzero(np.linalg.norm(captured[0], axis=1)) == 3
    assert not np.array_equal(captured[0], captured[2])
    np.testing.assert_array_equal(p, original)


def test_recorder_shutdown(monkeypatch):
    import signal
    from types import SimpleNamespace

    from scripts import record_pair

    calls = []

    def start(command, start_new_session):
        assert start_new_session
        calls.append(command)
        return SimpleNamespace(pid=len(calls), poll=lambda: None, wait=lambda: None)

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(record_pair.subprocess, "Popen", start)
    monkeypatch.setattr(record_pair.time, "sleep", interrupt)
    monkeypatch.setattr(record_pair.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    record_pair.main(["info 'camera info'", "main bag"])
    assert calls == [
        ["info", "camera info"],
        ["main", "bag"],
        (1, signal.SIGINT),
        (2, signal.SIGINT),
    ]


def test_calib_clearance(tmp_path, phantom):
    from saintsim.charuco import calibration_view
    from saintsim.landmarks import volume_pose

    adf = phantom / "phantom01.yaml"
    board = yaml.safe_load((SIM / "config/charuco.yaml").read_text())
    rig = yaml.safe_load((SIM / "config/rig.yaml").read_text())
    source = SIM / "config/microscope_view.yaml"
    path = tmp_path / "calib.yaml"
    calibration_view(source, path, board["calib_sequence"]["rig_lift_m"])
    p, f, u, d = charuco.camera_pose_from_cpf(path)
    _, f0, u0, d0 = charuco.camera_pose_from_cpf(source)
    np.testing.assert_allclose([f, u], [f0, u0], atol=1e-12)
    assert d == pytest.approx(d0)
    z_limit = yaml.safe_load(adf.read_text())["VOLUME mastoidectomy_volume"]["dimensions"]["z"] / 2
    assert min(p[2], (p + 0.0265083 * np.cross(f, u))[2]) > z_limit
    T = volume_pose(adf)
    poses = charuco.world_poses(path, adf, rig, board)
    for x in [-0.025, 0.025]:
        for y in [-0.0175, 0.0175]:
            W = poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply([x, y, 0])
            assert np.all(((W - T[:3, 3]) @ T[:3, :3])[:, 2] > z_limit)


def test_disparity_matches_real_pair():
    """The sim pair must reproduce Juan's projection matrices, not just the focal length."""
    from saintsim import rig as model

    rig = yaml.safe_load((SIM / "config/rig.yaml").read_text())
    truth = model.camera_truth(rig)
    KL, KR = np.array(truth["K_left"]), np.array(truth["K_right"])
    PR = np.c_[KR, KR @ np.array(truth["T"])]
    assert PR[0, 3] == pytest.approx(-251.674859, abs=1e-3)
    X = np.array([0.004, -0.003, 0.463, 1.0])
    left, right = KL @ X[:3], PR @ X
    d = left[0] / left[2] - right[0] / right[2]
    offset = KR[0, 2] - KL[0, 2]
    assert offset == pytest.approx(492.150666)
    assert 0 < d < 416  # FoundationStereo's default search range
    assert KL[0, 0] * -truth["T"][0] / (d + offset) == pytest.approx(0.463)
    adf = model.camera_adf(rig)
    for name, K in (("simMicroL", KL), ("simMicroR", KR)):
        k = adf[name]["camera intrinsics"]
        assert [k["fx"], k["fy"], k["cx"], k["cy"]] == [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
