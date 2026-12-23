"""Virtual ChArUco board: texture PNG + textured OBJ plane + AMBF body ADF, and a
sequence of board poses in front of the simulated microscope for a calibration run.

The board lies in its own x-y plane, normal +z, centred on its origin. The pose
sequence keeps the board facing the camera (normal toward the camera) with random
tilts, like holding the board up vertically in front of the microscope on the bench.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def make_texture(cfg: dict, out_png: Path) -> tuple[float, float]:
    """Render the board image with OpenCV. Returns board size (w, h) in metres."""
    import cv2  # opencv-contrib-python, or OpenCV >= 4.7 which has aruco built in

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    board = cv2.aruco.CharucoBoard((cfg["squares_x"], cfg["squares_y"]), cfg["square_m"],
                                   cfg["marker_m"], dictionary)
    px = cfg["texture_px_per_square"]
    img = board.generateImage((cfg["squares_x"] * px, cfg["squares_y"] * px), marginSize=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    return cfg["squares_x"] * cfg["square_m"], cfg["squares_y"] * cfg["square_m"]


def write_plane_obj(width: float, height: float, png_name: str, obj_path: Path) -> None:
    """Two-triangle textured quad, plus a thin back so it is visible from both sides."""
    w2, h2 = width / 2, height / 2
    mtl = obj_path.with_suffix(".mtl")
    mtl.write_text(f"newmtl board\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {png_name}\n")
    obj_path.write_text(
        f"mtllib {mtl.name}\no charuco_board\n"
        f"v {-w2} {-h2} 0\nv {w2} {-h2} 0\nv {w2} {h2} 0\nv {-w2} {h2} 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
        "usemtl board\ns off\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n"
    )
    # CHECK in AMBF: texture orientation (marker ids must read correctly in the render).


def board_adf(mesh_dir: str, mesh_file: str) -> dict:
    body = {
        "name": "charuco_board",
        "mesh": mesh_file,
        "collision mesh type": "CONVEX_HULL",
        "mass": 0.0,
        "inertia": {"ix": 0.0, "iy": 0.0, "iz": 0.0},
        "scale": 1.0,
        "location": {"position": {"x": 0.0, "y": 0.0, "z": 0.0},
                     "orientation": {"r": 0.0, "p": 0.0, "y": 0.0}},
        "passive": True,
        "visible": True,
        "collision groups": [],
    }
    return {
        "bodies": ["BODY charuco_board"],
        "joints": [],
        "high resolution path": mesh_dir,
        "low resolution path": mesh_dir,
        "ignore inter-collision": True,
        "namespace": "/ambf/env/",
        "BODY charuco_board": body,
    }


def camera_pose_from_cpf(cpf_yaml: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(position, forward, up, distance to look-at point) of main_camera from an AMBF --cpf file."""
    cam = yaml.safe_load(Path(cpf_yaml).read_text())["main_camera"]
    p = np.array([cam["location"][k] for k in "xyz"], dtype=np.float64)
    look = np.array([cam["look at"][k] for k in "xyz"], dtype=np.float64)
    up = np.array([cam["up"][k] for k in "xyz"], dtype=np.float64)
    fwd = (look - p) / np.linalg.norm(look - p)
    up = up - fwd * (up @ fwd)
    return p, fwd, up / np.linalg.norm(up), float(np.linalg.norm(look - p))


def calib_poses(cam_p, cam_fwd, cam_up, seq: dict, field_w_m: float, field_h_m: float) -> np.ndarray:
    """(N, 7) world poses x,y,z,qx,qy,qz,qw of the board for a calibration run."""
    rng = np.random.default_rng(seq["seed"])
    right = np.cross(cam_fwd, cam_up)
    # Board frame facing the camera: board +z toward camera, board +y along camera up.
    R_face = np.column_stack([-right, cam_up, -cam_fwd])
    if np.linalg.det(R_face) < 0:
        R_face[:, 0] *= -1
    out = []
    for _ in range(seq["n_poses"]):
        tilt = np.deg2rad(rng.uniform(-seq["max_tilt_deg"], seq["max_tilt_deg"], size=2))
        spin = np.deg2rad(rng.uniform(-15, 15))
        R = R_face @ Rotation.from_euler("xyz", [tilt[0], tilt[1], spin]).as_matrix()
        off = rng.uniform(-1, 1, size=2) * seq["max_offset_frac"] * np.array([field_w_m, field_h_m])
        dz = rng.uniform(-1, 1) * seq["depth_jitter_m"]
        p = cam_p + (seq["working_distance_m"] + dz) * cam_fwd + off[0] * right + off[1] * cam_up
        out.append(np.concatenate([p, Rotation.from_matrix(R).as_quat()]))
    return np.asarray(out)
