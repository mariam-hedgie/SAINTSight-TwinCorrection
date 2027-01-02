import warnings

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


@pytest.mark.parametrize("method", [sync.correlate, sync.match_peaks])
@pytest.mark.parametrize("offset", [0.8, -2.0, 30.0])
def test_warns_when_clocks_are_far_apart(offset, method):
    for hz in (None, 0.6):
        with pytest.warns(UserWarning, match="clocks"):
            method(*records(offset, hz))


@pytest.mark.parametrize("method", [sync.correlate, sync.match_peaks])
def test_no_warning_inside_the_search(method):
    for offset in (0.0, -0.08, 0.45):
        for hz in (None, 0.3, 0.6, 1.0):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                method(*records(offset, hz))


def test_estimate_returns_correlation_when_both_agree():
    for offset in (0.0, -0.08, 0.25):
        data = records(offset, seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimate, agreed = sync.estimate_offset(*data)
        assert agreed and estimate == sync.correlate(*data)[0]


@pytest.mark.parametrize("offset", [0.45, 0.50, 0.53])
def test_estimate_warns_when_peaks_disagree_near_the_edge(offset):
    with pytest.warns(UserWarning, match="peak matching"):
        estimate, agreed = sync.estimate_offset(*records(offset, 0.6))
    assert not agreed
    assert abs(estimate - offset) < 0.008
