"""Checks for the non-ROS helpers: python3 -m pytest sim_data/tests -q"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from saintsim import charuco, motion, rig, voxels  # noqa: E402
from saintsim.poses_csv import read_poses, write_poses  # noqa: E402

CFG = Path(__file__).resolve().parent.parent / "config"


def test_voxel_centres_span_volume():
    info = voxels.VolumeInfo(np.zeros(3), np.array([0, 0, 0, 1.0]), np.array([0.1, 0.2, 0.3]), np.array([10, 20, 30.0]))
    pts = voxels.indices_to_phantom(np.array([[0, 0, 0], [9, 19, 29]]), info)
    assert np.allclose(pts[0], [-0.045, -0.095, -0.145])
    assert np.allclose(pts[1], [0.045, 0.095, 0.145])


def test_phantom_to_parent_rotation():
    q = Rotation.from_euler("z", 90, degrees=True).as_quat()
    info = voxels.VolumeInfo(np.array([1.0, 0, 0]), q, np.ones(3), np.ones(3))
    assert np.allclose(voxels.phantom_to_parent(np.array([[1.0, 0, 0]]), info), [[1, 1, 0]])


def test_rig_focal_roundtrip(tmp_path):
    r = yaml.safe_load((CFG / "rig.yaml").read_text())
    fov = rig.vertical_fov_rad(r["intrinsics"]["fy_px"], r["image"]["height"])
    assert math.isclose((r["image"]["height"] / 2) / math.tan(fov / 2), r["intrinsics"]["fy_px"])
    rig.write_rig(CFG / "rig.yaml", tmp_path / "adf.yaml", tmp_path / "truth.yaml")
    adf = yaml.safe_load((tmp_path / "adf.yaml").read_text())
    assert adf["simMicroR"]["location"]["y"] == r["stereo"]["baseline_m"]
    assert yaml.safe_load((tmp_path / "truth.yaml").read_text())["T"][0] == -r["stereo"]["baseline_m"]


def test_marker_poses_put_tip_on_path(tmp_path):
    marker_T_tip = motion.transform_from_tf_entry({"x": 0.12, "y": -0.13, "z": -0.05}, {"r": 0.1, "p": 0.2, "y": 2.8})
    q_tip = Rotation.from_euler("xyz", [0.3, -0.2, 1.0]).as_quat()
    tip = motion.spiral([0.01, 0.02, -0.03], [0, 0, -1], 0.002, 0.0005, 2, 0.002)
    poses = motion.tip_path_to_marker_poses(tip, q_tip, marker_T_tip)
    write_poses(tmp_path / "m.csv", poses)
    back = read_poses(tmp_path / "m.csv")
    for p, want in zip(back[::50], tip[::50]):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_quat(p[3:]).as_matrix(), p[:3]
        assert np.allclose((T @ marker_T_tip)[:3, 3], want, atol=1e-7)


def test_line_and_sinusoid_shapes():
    line = motion.line_plunge([0, 0, 0], [0, 0, -1], 0.003, 0.002)
    assert np.isclose(line[:, 2].min(), -0.003) and np.allclose(line[-1], 0)
    s = motion.sinusoid([0, 0, 0], [1, 0, 0], 0.005, 0.2, 10)
    assert len(s) == 1000 and np.isclose(np.abs(s[:, 0]).max(), 0.005, atol=1e-5)


def test_calib_poses_face_camera():
    seq = dict(yaml.safe_load((CFG / "charuco.yaml").read_text())["calib_sequence"], working_distance_m=0.25)
    p, fwd, up = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    poses = charuco.calib_poses(p, fwd, up, seq, 0.06, 0.034)
    assert len(poses) == seq["n_poses"]
    for row in poses:
        normal = Rotation.from_quat(row[3:]).as_matrix()[:, 2]
        assert normal @ -fwd > math.cos(math.radians(seq["max_tilt_deg"] * 1.5 + 1))
        assert abs(row[0] - seq["working_distance_m"]) <= seq["depth_jitter_m"] + 1e-9


def test_charuco_texture(tmp_path):
    import pytest
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV without aruco")
    cfg = yaml.safe_load((CFG / "charuco.yaml").read_text())
    w, h = charuco.make_texture(cfg, tmp_path / "b.png")
    charuco.write_plane_obj(w, h, "b.png", tmp_path / "b.obj")
    img = cv2.imread(str(tmp_path / "b.png"), cv2.IMREAD_GRAYSCALE)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    corners, ids, _ = cv2.aruco.ArucoDetector(d).detectMarkers(cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255))
    assert ids is not None and len(ids) == (cfg["squares_x"] * cfg["squares_y"]) // 2
