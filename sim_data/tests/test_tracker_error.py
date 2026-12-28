"""Mac contracts for the tracker error model. No ROS or sealed inputs."""

import numpy as np
import pytest
from saintsim.poses_csv import read_poses
from scipy.spatial.transform import Rotation
from twin_correction import tracker_error as model


def test_pivot_rotates_with_marker():
    poses = np.zeros((2, 7))
    poses[:, :3] = [1, 2, 3]
    poses[:, 3:] = Rotation.from_euler("z", [[0], [90]], degrees=True).as_quat()
    cfg = {"pivot": {"enabled": True, "offset_mm": [1, 0, 0]}}
    out = model.perturb([0, 1], poses, np.random.default_rng(0), cfg)
    np.testing.assert_allclose(
        out[:, :3] - poses[:, :3], [[0.001, 0, 0], [0, 0.001, 0]], atol=1e-12
    )


def test_pivot(phantom):
    poses = read_poses(phantom / "motions/atracsys_touching_surface.csv")
    R = Rotation.from_quat(poses[:, 3:])
    p = np.array([0.125657, -0.137231, -0.0570812])
    for d in np.vstack([np.eye(3), -np.eye(3)]) * 0.001:
        shift = model.pivot_error(poses, d)
        np.testing.assert_allclose(
            poses[:, :3] + shift + R.apply(p), poses[:, :3] + R.apply(p + d), rtol=0, atol=1e-12
        )


def test_registration_fit_and_direction(phantom):
    from saintsim.landmarks import body_pose, load_landmarks

    x, y = load_landmarks(phantom)
    P, delta = model.registration_error(x, y, np.zeros_like(y))
    expected = body_pose(phantom / "phantom01.yaml")
    assert np.linalg.norm(P[:3, 3] - expected[:3, 3]) < 0.00001
    assert Rotation.from_matrix(P[:3, :3].T @ expected[:3, :3]).magnitude() < np.deg2rad(0.01)
    assert np.sqrt(np.mean(np.sum((x @ P[:3, :3].T + P[:3, 3] - y) ** 2, axis=1))) == pytest.approx(
        0.000957, abs=0.00001
    )
    np.testing.assert_allclose(delta, np.eye(4), atol=1e-12)
    turn = Rotation.from_euler("y", 0.05).as_matrix()
    noisy = (y - y.mean(0)) @ turn.T + y.mean(0) + [0.001, 0, 0]
    _, delta = model.registration_error(x, y, noisy - y)
    np.testing.assert_allclose(noisy @ delta[:3, :3].T + delta[:3, 3], y, atol=1e-12)


@pytest.mark.parametrize("sigma,expected", [(1, [0.32, 0.61, 0.81]), (0.5, [0.16, 0.30, 0.40])])
def test_site_noise(phantom, sigma, expected):
    from saintsim.landmarks import load_landmarks

    x, y = load_landmarks(phantom)
    poses = read_poses(phantom / "motions/atracsys_touching_surface.csv")
    mid = poses[len(poses) // 2]
    site = mid[:3] + Rotation.from_quat(mid[3:]).apply([0.125657, -0.137231, -0.0570812])
    rng = np.random.default_rng(20261223)
    for count, goal in zip([1, 3, 5], expected):
        shifts = []
        for _ in range(3000):
            noise = np.zeros_like(y)
            noise[rng.choice(len(x), count, replace=False)] = rng.normal(
                0, sigma / 1000, (count, 3)
            )
            _, delta = model.registration_error(x, y, noise)
            shifts.append(np.linalg.norm(delta[:3, :3] @ site + delta[:3, 3] - site))
        assert np.mean(shifts) * 1000 == pytest.approx(goal, rel=0.1)


def test_registration_translation_and_degenerate_points():
    body = np.array([[0.0, 0, 0], [0.02, 0, 0], [0, 0.01, 0]])
    touches = body + [0.1, 0.2, 0.3]
    _, delta = model.registration_error(body, touches, np.tile([0.001, 0, 0], (3, 1)))
    np.testing.assert_allclose(delta[:3, 3], [-0.001, 0, 0], atol=1e-12)
    line = np.arange(9).reshape(3, 3)
    with pytest.raises(ValueError, match="collinear"):
        model.registration_error(line, touches, np.zeros_like(body))
    with pytest.raises(ValueError, match="matched"):
        model.registration_error(body, touches, np.zeros(3))


def test_registration_never_reflects():
    body = np.vstack([np.zeros(3), np.diag([0.01, 0.02, 0.03])])
    mirrored = body * [-1, 1, 1]
    clean, delta = model.registration_error(body, mirrored, body - mirrored)
    for transform in (clean, delta):
        assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)


def test_freeplay():
    # Synthetic inputs only. The two knots are 0.5 seconds apart.
    t = np.arange(100) * 0.01
    poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (len(t), 1))
    poses[:, 0] = 0.01 * t
    cfg = {"axis_marker": [0, 0, 1], "size_mm": 1.5, "model": "drift", "interval_s": 0.5}

    def draw(seed):
        return model.freeplay(t, poses, cfg, np.random.default_rng(seed))

    offset = draw(1)
    assert offset.shape == (len(t), 3) and np.isfinite(offset).all()
    np.testing.assert_array_equal(offset, draw(1))
    assert np.any(offset) and np.max(np.linalg.norm(offset, axis=1)) < 0.02
    assert not np.allclose(offset, draw(2))
    assert not np.allclose(offset[0], offset[50])
    # A smooth change between random lateral offsets, independent of sample rate.
    np.testing.assert_allclose(offset[:, 2], 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(offset[[0, 50]], axis=1), 0.0015)
    assert np.max(np.linalg.norm(offset, axis=1)) <= 0.0015 + 1e-12
    np.testing.assert_allclose(offset[25], (offset[0] + offset[50]) / 2, atol=1e-12)
    poses[:, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()
    turned = model.freeplay(t[::2], poses[::2], cfg, np.random.default_rng(1))
    expected = Rotation.from_quat(poses[::2, 3:]).apply(offset[::2])
    np.testing.assert_allclose(turned, expected, atol=1e-12)


def test_motion_freeplay_reverses_and_ignores_axial_travel():
    # A stationary marker rotating around z moves the tip because of the lever arm.
    poses = np.zeros((5, 7))
    angles = np.array([0, 90, 0, 0, 0])[:, None]
    poses[:, 3:] = Rotation.from_euler("z", angles, degrees=True).as_quat()
    poses[-1, 2] = 0.01
    cfg = {
        "model": "motion",
        "axis_marker": [0, 0, 1],
        "size_mm": 1.5,
        "pivot_marker_m": [0.1, 0, 0],
    }
    shift = model.freeplay(np.arange(5), poses, cfg, np.random.default_rng(0))
    expected = np.array([-1, 1, 0]) * 0.0015 / np.sqrt(2)
    np.testing.assert_allclose(shift[1], expected, atol=1e-12)
    np.testing.assert_allclose(shift[2], -expected, atol=1e-12)
    np.testing.assert_array_equal(shift[0], 0)
    np.testing.assert_allclose(shift[3:], shift[2:3].repeat(2, axis=0), atol=1e-12)


def test_motion_lag_resists_jitter_and_holds_at_rest():
    poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (7, 1))
    poses[:, 1] = np.array([0, 2, 1.99, 2, 2, 1.5, -2]) / 1000
    cfg = {"model": "motion", "axis_marker": [1, 0, 0], "size_mm": 1.0, "pivot_marker_m": [0, 0, 0]}
    lag = model.freeplay(np.arange(7) * 0.01, poses, cfg, np.random.default_rng(0))
    np.testing.assert_allclose(1000 * lag[:, 1], [0, 1, 0.99, 1, 1, 0.5, -1], atol=1e-12)
    np.testing.assert_array_equal(lag[:, [0, 2]], 0)
    poses[-1, 3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
    lag = model.freeplay(np.arange(7) * 0.01, poses, cfg, np.random.default_rng(0))
    np.testing.assert_allclose(lag[-1], 0, atol=1e-12)


def test_all_sources_and_independent_draws(phantom):
    from saintsim.landmarks import load_landmarks

    t = np.arange(5) * 0.1
    poses = np.tile([0.1, 0.2, 0.3, 0, 0, 0, 1.0], (5, 1))
    poses[1::2, 6] = -1
    before = poses.copy()
    cfg = {
        "pivot": {"enabled": True, "offset_mm": [1, 0, 0]},
        "registration": {
            "enabled": True,
            "points": load_landmarks(phantom),
            "count": 3,
            "sigma_mm": 0.5,
            "seed": 22,
        },
        "freeplay": {
            "enabled": True,
            "model": "drift",
            "axis_marker": [1, 0, 0],
            "seed": 33,
            "size_mm": 1.5,
            "interval_s": 0.2,
        },
        "trace": {},
    }
    out = model.perturb(t, poses, np.random.default_rng(10), cfg)
    trace = cfg["trace"]
    delta = np.array(trace["registration_w"])
    shifts = np.array(trace["freeplay_w_m"])
    expected = (poses[:, :3] + [0.001, 0, 0] + shifts) @ delta[:3, :3].T + delta[:3, 3]
    np.testing.assert_allclose(out[:, :3], expected)
    np.testing.assert_array_equal(poses, before)
    assert np.all(np.sum(out[:-1, 3:] * out[1:, 3:], axis=1) >= 0)
    play_only = {"freeplay": cfg["freeplay"], "trace": {}}
    model.perturb(t, poses, np.random.default_rng(10), play_only)
    np.testing.assert_array_equal(play_only["trace"]["freeplay_w_m"], shifts)


@pytest.mark.parametrize(
    "bad",
    [
        {"axis_marker": [1, 1, 0]},
        {"model": "unknown"},
        {"interval_s": 0},
        {"size_mm": -1},
    ],
)
def test_invalid_freeplay(bad):
    cfg = {"model": "drift", "axis_marker": [0, 0, 1], "size_mm": 1, "interval_s": 0.5, "seed": 33}
    cfg.update(bad)
    with pytest.raises(ValueError):
        model.freeplay([0], np.array([[0.0, 0, 0, 0, 0, 0, 1]]), cfg, np.random.default_rng(1))


def test_combine():
    poses = np.array([[1.0, 0, 0, 0, 0, 0, 1]])
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    delta[:3, 3] = [0, 0.01, 0]
    out = model.combine(poses, np.array([[0.001, 0, 0]]), delta, np.array([[0, 0.002, 0]]))
    np.testing.assert_allclose(out[0, :3], [-0.002, 1.011, 0], atol=1e-12)
    np.testing.assert_allclose(
        Rotation.from_quat(out[0, 3:]).as_matrix(), delta[:3, :3], atol=1e-12
    )


def test_combine_rotates_the_entire_tip_pose():
    # Non-parallel rotations catch a registration applied on the wrong side.
    marker = Rotation.from_euler("x", 90, degrees=True)
    pose = np.r_[0.03, 0.02, 0.01, marker.as_quat()][None, :]
    reg = np.eye(4)
    reg[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    reg[:3, 3] = [0.002, 0, 0]
    pivot = np.array([0, 0.1, 0])
    bias = np.array([0, 0, 0.001])
    play = np.array([[0, 0.002, 0]])
    out = model.combine(pose, model.pivot_error(pose, bias), reg, play)
    actual = out[0, :3] + Rotation.from_quat(out[0, 3:]).apply(pivot)
    tip = pose[0, :3] + marker.apply(pivot + bias) + play[0]
    np.testing.assert_allclose(actual, (reg @ np.r_[tip, 1])[:3], atol=1e-12)


def test_seeds_and_quaternions(phantom):
    from saintsim.landmarks import load_landmarks

    poses = read_poses(phantom / "motions/atracsys_touching_surface.csv")
    cfg = {
        "registration": {
            "enabled": True,
            "count": 3,
            "sigma_mm": 1.0,
            "seed": 11,
            "points": load_landmarks(phantom),
        }
    }

    def run(seed):
        return model.perturb(np.arange(len(poses)) * 0.01, poses, np.random.default_rng(seed), cfg)

    out = run(1)
    np.testing.assert_array_equal(out, run(1))
    assert not np.array_equal(out, run(2))
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:], axis=1), 1, atol=1e-12, rtol=0)
    assert np.all((out[1:, 3:] * out[:-1, 3:]).sum(1) >= 0)
