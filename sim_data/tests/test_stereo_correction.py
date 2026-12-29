"""Stereo reconstruction and correction steps on data with a known answer.

A test is skipped while the function it needs raises NotImplementedError. Tolerances are for
clean synthetic data. Passing them says nothing yet about simulator or real images.
"""

import functools
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from saintsim.rig import camera_truth
from scipy.spatial.transform import Rotation
from twin_correction import (
    align_undrilled,
    calibrate,
    ct_anchor,
    fixed_error,
    reconstruct,
    track_pose,
    when_to_correct,
)

CFG = Path(__file__).resolve().parents[1] / "config"
RIG = yaml.safe_load((CFG / "rig.yaml").read_text())
BOARD = yaml.safe_load((CFG / "charuco.yaml").read_text())


def skip_until_written(test):
    @functools.wraps(test)
    def run(*args, **kwargs):
        try:
            return test(*args, **kwargs)
        except NotImplementedError as error:
            name = error.__traceback__
            while name.tb_next:
                name = name.tb_next
            pytest.skip(f"{name.tb_frame.f_code.co_name} is not written yet")

    return run


def transform(rotvec_deg=(0, 0, 0), t_mm=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    T[:3, 3] = np.asarray(t_mm) / 1000
    return T


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def error_mm(T, truth, points):
    """Largest distance between the points moved by T and by the truth."""
    return 1000 * np.linalg.norm(apply(T, points) - apply(truth, points), axis=1).max()


def dome(n, rng, half=0.015):
    """Points on a gently domed, bumpy bone surface, metres, phantom frame."""
    x, y = rng.uniform(-half, half, (2, n))
    z = 0.01 - 6 * x**2 - 9 * y**2 + 0.0006 * np.sin(x / 0.003) * np.cos(y / 0.004)
    return np.column_stack([x, y, z])


def render_plane(texture, metres_per_px, plane_to_left, truth):
    """Both eyes' view of a textured plane. Texture x right, y down, origin at its corner."""
    size = tuple(truth["image_size"])
    # Pixel (0, 0) is centred half a pixel in from the corner.
    to_plane = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1 / metres_per_px]]) * metres_per_px
    images = []
    for K, R, t in (
        (truth["K_left"], np.eye(3), np.zeros(3)),
        (truth["K_right"], np.array(truth["R"]), np.array(truth["T"])),
    ):
        Rc, tc = R @ plane_to_left[:3, :3], R @ plane_to_left[:3, 3] + t
        H = np.array(K) @ np.column_stack([Rc[:, 0], Rc[:, 1], tc]) @ to_plane
        images.append(cv2.warpPerspective(texture, H, size, flags=cv2.INTER_AREA, borderValue=128))
    return images


# Calibration


def board_texture():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD["dictionary"]))
    shape = (BOARD["squares_x"], BOARD["squares_y"])
    board = cv2.aruco.CharucoBoard(shape, BOARD["square_m"], BOARD["marker_m"], dictionary)
    px = BOARD["texture_px_per_square"]
    return board.generateImage((shape[0] * px, shape[1] * px), marginSize=0), BOARD["square_m"] / px


def board_pose(tilt_deg, spin_deg, depth_m, truth):
    """Pose of the board's top-left corner with the board centred between the two views."""
    half = BOARD["square_m"] * np.array([BOARD["squares_x"], BOARD["squares_y"], 0]) / 2
    K_left, K_right = np.array(truth["K_left"]), np.array(truth["K_right"])
    middle = np.array(truth["image_size"]) / 2 - (K_left[:2, 2] + K_right[:2, 2]) / 2
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [*tilt_deg, spin_deg], degrees=True).as_matrix()
    centre = np.r_[middle * depth_m / K_left[0, 0], depth_m]
    centre[0] -= truth["T"][0] / 2
    T[:3, 3] = centre - T[:3, :3] @ half
    return T


@skip_until_written
def test_board_corners_are_found_and_blank_image_is_empty():
    texture, scale = board_texture()
    truth = camera_truth(RIG)
    left, _ = render_plane(texture, scale, board_pose((10, -5), 3, 0.463, truth), truth)
    ids, pixels = calibrate.detect_corners(left, BOARD)
    assert len(ids) == len(pixels) and len(np.unique(ids)) == len(ids) and len(ids) >= 30
    ids, pixels = calibrate.detect_corners(np.full_like(left, 128), BOARD)
    assert len(ids) == len(pixels) == 0


@skip_until_written
def test_calibration_recovers_the_rig(tmp_path):
    texture, scale = board_texture()
    truth = camera_truth(RIG)
    rng = np.random.default_rng(0)
    for i in range(14):
        pose = board_pose(
            rng.uniform(-30, 30, 2), rng.uniform(-10, 10), rng.uniform(0.45, 0.475), truth
        )
        for side, image in zip(("left", "right"), render_plane(texture, scale, pose, truth)):
            cv2.imwrite(str(tmp_path / f"{side}_{i:04d}.png"), image)
    found = calibrate.calibrate(tmp_path, BOARD)
    assert set(found) >= {"image_size", "K_left", "K_right", "D_left", "D_right", "R", "T"}
    yaml.safe_dump(found)  # plain lists only
    assert list(found["image_size"]) == truth["image_size"]
    # One lens parameter can hide in another, so check what depth depends on: where the
    # calibrated pair puts a point that the true pair sees.
    points = np.column_stack(
        [*rng.uniform(-0.01, 0.01, (2, 50)) + [[0.005], [0]], rng.uniform(0.45, 0.475, 50)]
    )
    seen = [project(points, truth, eye) for eye in ("left", "right")]
    depth = triangulate(*seen, found)[:, 2]
    assert np.abs(depth / points[:, 2] - 1).max() < 0.005


def project(points, calib, eye):
    pose = (
        (np.eye(3), np.zeros(3)) if eye == "left" else (np.array(calib["R"]), np.array(calib["T"]))
    )
    x = points @ pose[0].T + np.ravel(pose[1])
    x = x @ np.array(calib[f"K_{eye}"]).T
    return x[:, :2] / x[:, 2:]


def triangulate(left_px, right_px, calib):
    P, rays = [], []
    for eye, px in (("left", left_px), ("right", right_px)):
        K, D = np.array(calib[f"K_{eye}"], float), np.array(calib[f"D_{eye}"], float)
        rays.append(cv2.undistortPoints(px[:, None], K, D)[:, 0].T)
    P.append(np.eye(3, 4))
    P.append(np.column_stack([np.array(calib["R"], float), np.ravel(calib["T"])]))
    X = cv2.triangulatePoints(P[0], P[1], rays[0], rays[1])
    return (X[:3] / X[3]).T


# Stereo to 3D points

GEOMETRY = {
    "f_px": 9494.0,
    "baseline_m": 0.0265,
    "cx_px": 858.0,
    "cy_px": 617.0,
    "doffs_px": 492.0,
    "R_rect": np.eye(3),
}


@skip_until_written
def test_disparity_becomes_the_right_point():
    d = np.full((1080, 1920), np.nan)
    point = np.array([0.004, -0.003, 0.46])
    u, v = 9494 * point[:2] / point[2] + [858, 617]
    u, v = round(u), round(v)
    d[v, u] = 9494 * 0.0265 / 0.46 - 492
    found = reconstruct.to_points(d, GEOMETRY)
    assert found.shape == (1, 3)
    assert np.allclose(found[0], point, atol=5e-5)


@skip_until_written
def test_points_beyond_zero_disparity_are_kept():
    d = np.full((4, 4), -5.0)  # valid here, because doffs_px is large
    d[0, 0] = np.nan
    points = reconstruct.to_points(d, GEOMETRY)
    assert len(points) == 15 and np.allclose(points[:, 2], 9494 * 0.0265 / 487)


@pytest.mark.parametrize("eye_rotation_deg", [(0, 0, 0), (0.1, 0.05, 0.2)])
@skip_until_written
def test_reconstruction_of_a_tilted_plane(eye_rotation_deg):
    truth = camera_truth(RIG)
    truth["R"] = Rotation.from_euler("xyz", eye_rotation_deg, degrees=True).as_matrix().tolist()
    rng = np.random.default_rng(1)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (1400, 2200, 3), np.uint8), (0, 0), 1.5)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)
    pose = transform((8, -5, 0))
    pose[:3, 3] = np.array([0.006, -0.001, 0.46]) - pose[:3, :3] @ [0.055, 0.035, 0]
    left, right = render_plane(texture, 5e-5, pose, truth)
    points, geometry = reconstruct.reconstruct(left, right, truth)
    assert len(points) > 200_000
    camera = points @ np.array(geometry["R_rect"])  # back to the left camera frame
    distance = np.abs((camera - pose[:3, 3]) @ pose[:3, 2])
    assert np.median(distance) < 0.15e-3 and np.percentile(distance, 90) < 0.5e-3


# CT anchor


@skip_until_written
def test_landmark_fit_and_held_out_error():
    rng = np.random.default_rng(2)
    truth = transform((20, -160, 35), (12, -4, 460))
    points = rng.uniform(-0.03, 0.03, (9, 3))
    camera = apply(np.linalg.inv(truth), points)
    T = ct_anchor.fit_landmarks(camera[:6], points[:6])
    assert np.isclose(np.linalg.det(T[:3, :3]), 1)
    assert error_mm(T, truth, camera) < 1e-6
    shifted = transform(t_mm=(0.3, 0, 0.4)) @ truth
    errors = ct_anchor.target_errors(shifted, camera[6:], points[6:])
    assert errors.shape == (3,) and np.allclose(errors, 0.5e-3)


@skip_until_written
def test_surface_refinement_removes_landmark_error():
    rng = np.random.default_rng(3)
    truth = transform((170, 5, -10), (3, 6, 460))
    seen = dome(4000, rng, half=0.010)
    cloud = apply(np.linalg.inv(truth), seen + rng.normal(0, 0.05e-3, seen.shape))
    start = transform((0.4, -0.3, 0.5), (0.5, -0.4, 0.5)) @ truth
    T = ct_anchor.refine_on_surface(cloud, dome(40000, rng), start)
    corners = cloud[:: len(cloud) // 50]
    assert error_mm(T, truth, corners) < 0.15 < error_mm(start, truth, corners)


# Pose tracking on intact bone


def bone_image(rng):
    return cv2.GaussianBlur(rng.integers(0, 255, (480, 640), np.uint8), (0, 0), 2)


@skip_until_written
def test_matches_stay_on_intact_bone():
    image = cv2.normalize(bone_image(np.random.default_rng(4)), None, 0, 255, cv2.NORM_MINMAX)
    moved = np.roll(image, (6, 11), axis=(0, 1))
    use = np.ones(image.shape, bool)
    use[:, 320:] = False
    matches = track_pose.match_features(moved, image, np.roll(use, (6, 11), axis=(0, 1)), use)
    assert matches.shape[1] == 4 and len(matches) >= 30
    assert (matches[:, 2] < 320.5).all()
    assert np.allclose(np.median(matches[:, :2] - matches[:, 2:], axis=0), [11, 6], atol=0.5)


@skip_until_written
def test_motion_ignores_wrong_matches():
    rng = np.random.default_rng(5)
    truth = transform((1, -2, 3), (1, 2, -1))
    now = dome(200, rng) + [0, 0, 0.46]
    before = apply(truth, now)
    before[:60] += rng.uniform(-0.01, 0.01, (60, 3))
    T, inliers = track_pose.estimate_motion(now, before)
    assert inliers.shape == (200,) and inliers[60:].all() and inliers[:60].sum() < 10
    assert error_mm(T, truth, now) < 0.05


# Camera misalignment and when to correct


@skip_until_written
def test_undrilled_mask_uses_the_margin():
    points = np.array([[0, 0, 0], [0.0019, 0, 0], [0.0021, 0, 0]])
    assert align_undrilled.undrilled(points, np.zeros((1, 3))).tolist() == [False, False, True]


@skip_until_written
def test_camera_shift_is_removed_but_cavity_shift_is_kept():
    rng = np.random.default_rng(6)
    intact = dome(40000, rng)
    seen = dome(6000, rng)
    # The real cavity is 1 mm along x from where the twin has it.
    real = np.hypot(seen[:, 0] - 0.001, seen[:, 1]) < 0.003
    seen[real, 2] -= 0.003
    # A solid block of removed bone, deeper than the cavity floor.
    x, y, z = np.mgrid[-3:3.1:0.5, -3:3.1:0.5, 5:11:0.5].reshape(3, -1) / 1000
    inside = np.hypot(x, y) < 0.003
    removed = np.column_stack([x, y, z])[inside]
    camera = transform((0.2, -0.1, 0.3), (0.6, -0.5, 0.4))
    cloud = apply(camera, seen + rng.normal(0, 0.05e-3, seen.shape))
    T, uncertainty = align_undrilled.align_undrilled(cloud, intact, removed)
    assert 1000 * np.linalg.norm(apply(T, cloud) - seen, axis=1).max() < 0.25
    assert 0 < uncertainty < 0.5e-3


@skip_until_written
def test_flat_patch_reports_more_uncertainty():
    rng = np.random.default_rng(7)
    bumpy, flat = dome(20000, rng), dome(20000, rng)
    flat[:, 2] = 0.01
    removed = np.array([[0, 0, 0.01]])
    noise = rng.normal(0, 0.05e-3, (4000, 3))
    results = [
        align_undrilled.align_undrilled(s[:4000] + noise, s, removed)[1] for s in (bumpy, flat)
    ]
    assert results[1] > 2 * results[0]


@skip_until_written
def test_weak_corrections_are_skipped():
    rule = when_to_correct.should_correct
    assert not rule(0.0, 0.2e-3)
    assert not rule(0.2e-3, 0.5e-3)
    assert rule(2.0e-3, 0.2e-3)
    assert not rule(2.0e-3, 0.2e-3, confidence=0.0)


# Fixed-error fit inputs


@skip_until_written
def test_voxel_surface_distance_and_gradient():
    centres = (np.stack(np.indices((60, 60, 60)), -1) + 0.5 - 30) * 0.35
    ball = np.linalg.norm(centres, axis=-1) < 7
    surface = fixed_error.VoxelSurface(ball, np.full(3, 0.35))
    directions = Rotation.random(200, random_state=0).apply([0, 0, 1])
    for radius in (5.5, 7.0, 8.5):
        value = surface.value(directions * radius)
        assert np.abs(value - (radius - 7)).max() < 0.35
    grad = surface.grad(directions * 8)
    assert np.einsum("ij,ij->i", grad, directions).min() > 0.8


@skip_until_written
def test_cut_labels():
    rng = np.random.default_rng(8)
    before = dome(40000, rng)
    after = dome(3000, rng)
    cut = np.hypot(after[:, 0], after[:, 1]) < 0.003
    after[cut, 2] -= 0.002
    outside = np.array([[0.05, 0.05, 0.01]])
    labels = fixed_error.label_cut(np.vstack([after, outside]), before)
    assert labels[-1] == -1
    kept = labels[:-1] != -1
    assert kept.mean() > 0.9
    assert (labels[:-1][kept] == cut[kept]).mean() > 0.98
