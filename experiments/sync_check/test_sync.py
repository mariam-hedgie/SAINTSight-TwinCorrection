import numpy as np
import pytest

import sync
from synthetic import records


@pytest.mark.parametrize("offset", [0.040, -0.040, 0.0517])
@pytest.mark.parametrize("method", [sync.correlate, sync.match_peaks])
def test_known_offsets(offset, method):
    for seed in range(3):
        assert abs(method(*records(offset, seed=seed))[0] - offset) < 0.008


def test_flipped_sign_and_1d_input():
    ta, a, tb, b = records(0.040, seed=1)
    x, y = sync.main_axis(a), sync.main_axis(b)
    for flip in (1, -1):
        assert abs(sync.correlate(ta, x, tb, flip * y)[0] - 0.040) < 0.008
        assert abs(sync.match_peaks(ta, x, tb, flip * y)[0] - 0.040) < 0.008


def test_positive_offset_means_camera_clock_is_later():
    ta, a, tb, b = records(0.0, seed=2)
    assert sync.correlate(ta, a, tb + 0.1, b)[0] > 0.09


def test_nan_without_reversals():
    t = np.linspace(0, 5, 1500)
    assert np.isnan(sync.match_peaks(t, t, t[::10], t[::10])[0])
