"""Mac contracts for Mariam's research functions. No ROS or sealed inputs."""

import numpy as np
import pytest
from saintsim.poses_csv import read_poses
from scipy.spatial.transform import Rotation
from your_parts import tracker_error as model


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


def test_freeplay():
    # Synthetic axis and size, independent of the eventual physical model.
    t = np.arange(100) * 0.01
    poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (len(t), 1))
    poses[:, 0] = 0.01 * t
    cfg = {"axis_marker": [0, 0, 1], "size_mm": 1.5}

    def draw(seed):
        return model.freeplay(t, poses, cfg, np.random.default_rng(seed))

    offset = draw(1)
    assert offset.shape == (len(t), 3) and np.isfinite(offset).all()
    np.testing.assert_array_equal(offset, draw(1))
    assert np.any(offset) and np.max(np.linalg.norm(offset, axis=1)) < 0.02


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
