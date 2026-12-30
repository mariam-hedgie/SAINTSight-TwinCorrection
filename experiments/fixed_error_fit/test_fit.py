import numpy as np
import pytest

from fit import BURR_RADIUS, SIMULATED_CUT_RADIUS, _step, fit, residuals
from synthetic import CENTRE, run_trial, scene


@pytest.mark.parametrize("mode", ["labeled", "composite"])
def test_jacobian_matches_central_differences(mode):
    data, _ = scene(1.5, np.random.default_rng(1), n_cut=100, n_uncut=100)
    theta = (np.array([0.2, -0.1, 0.3]), np.array([0.1, 0.2, -0.3]),
             _step((np.zeros(3),) * 2 + (np.eye(3),), np.r_[np.zeros(6), 2.0, -1.0, 3.0])[2])
    args = (*data, (np.eye(3), np.zeros(3)), CENTRE, 0.1, mode)
    J = residuals(theta, *args)[1]
    e = 1e-5
    num = np.stack([(residuals(_step(theta, e * u), *args)[0] - residuals(_step(theta, -e * u), *args)[0]) / (2 * e)
                    for u in np.eye(9)], axis=1)
    # Points that switch segment or branch within the step are not differentiable there.
    bad = np.abs(J - num).max(1) > 1e-2
    assert bad.mean() < 0.02


def test_recovers_known_errors_without_noise():
    data, truth = scene(3.0, np.random.default_rng(2), noise=0.0)
    burr, reg, res = run_trial(data, truth, "labeled", 0.02)
    assert burr < 0.03 and reg < 0.03
    assert len(res.unmeasured()) == 0


def test_flat_top_cannot_measure_in_plane_registration():
    data, truth = scene(3.0, np.random.default_rng(3), flat=True)
    cloud, is_cut, drill, phantom = data
    res = fit(cloud, is_cut, drill, phantom, CENTRE)
    weak = res.unmeasured()
    # x, y shift and rotation about the plate normal: three directions, all in those parameters.
    assert len(weak) == 3
    assert np.all(np.linalg.norm(weak[:, [3, 4, 8]], axis=1) > 0.95)
    assert np.linalg.norm(res.dp - truth[0]) < 0.1


def test_wrong_cut_radius_moves_the_burr_estimate():
    kw = dict(depth=3.0, noise=0.0, cut_radius=SIMULATED_CUT_RADIUS)
    data, truth = scene(rng=np.random.default_rng(2), **kw)
    assert run_trial(data, truth, "labeled", 0.02)[0] < 0.03
    data, truth = scene(rng=np.random.default_rng(2), fit_radius=BURR_RADIUS, **kw)
    assert run_trial(data, truth, "labeled", 0.02)[0] > 0.25
