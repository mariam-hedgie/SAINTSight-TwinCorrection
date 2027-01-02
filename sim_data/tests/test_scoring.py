"""Week 1 compares the sets of removed volume indices on an identical grid."""

import itertools
import json
import sys

import numpy as np
import pytest

from saintsim.scoring import compare_grids, tip_error
from scripts import evaluate


def grid(indices, mm=(1, 2, 3)):
    return set(indices), np.array([10, 10, 10]), np.asarray(mm)


def test_identical_removed_bone():
    ref = grid([(0, 0, 0), (1, 0, 0)])
    scores = compare_grids(ref, ref)
    assert scores["dice"] == 1
    assert scores["hd95_mm"] == 0


def test_shift_in_mm():
    ref = grid([(0, 1, 1), (1, 1, 1)])
    shifted = grid([(0, 1, 3), (1, 1, 3)])
    scores = compare_grids(ref, shifted)
    assert scores["dice"] == 0
    assert scores["hd95_mm"] == pytest.approx(6.0)  # Two 3 mm slices.


def test_hd95_uses_surface_only():
    solid = set(itertools.product(range(5), repeat=3))
    shell = solid - set(itertools.product(range(1, 4), repeat=3))
    scores = compare_grids(grid(solid), grid(shell))
    assert scores["dice"] < 1
    assert scores["hd95_mm"] == 0


def test_hd95_takes_larger_directed_percentile():
    small = grid([(0, 0, 0)])
    large = grid([(0, 0, 0), (0, 5, 0)])
    # Directed distances are [0] and [0, 10] mm. Pooling gives 9 mm.
    for ref, pred in [(small, large), (large, small)]:
        assert compare_grids(ref, pred)["hd95_mm"] == pytest.approx(9.5)


def test_empty_prediction(tmp_path, monkeypatch, capsys):
    ref = [(1, 2, 3)]
    scores = compare_grids(grid(ref), grid([]))
    assert scores["dice"] == 0
    assert np.isnan(scores["hd95_mm"])
    assert scores["missed_mm3"] == pytest.approx(6.0)
    with pytest.raises(ValueError, match="Empty ground truth"):
        compare_grids(grid([]), grid(ref))

    save(tmp_path, ref)
    save(tmp_path / "baseline/empty", np.empty((0, 3), dtype=int))
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path)])
    evaluate.main()
    output = capsys.readouterr().out
    assert output == (tmp_path / "eval.json").read_text()
    assert json.loads(output)["baseline"]["empty"]["hd95_mm"] is None


def test_tip_error_median_and_p95_in_mm():
    true = np.zeros((101, 3))
    inferred = true.copy()
    inferred[:, 1] = np.arange(101) * 1e-5  # 0 to 1 mm
    scores = tip_error(inferred, true)
    assert scores["tip_median_mm"] == pytest.approx(0.5)
    assert scores["tip_p95_mm"] == pytest.approx(0.95)
    assert scores["tip_poses"] == 101
    for bad in (inferred[:-1], np.full_like(true, np.nan)):
        with pytest.raises(ValueError):
            tip_error(bad, true)


def save(folder, idx, mm=(1, 2, 3)):
    (folder / "gt").mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "gt/removed_voxels.npz",
        indices=idx,
        volume_dims=np.asarray(mm) * 0.01,
        volume_count=[10, 10, 10],
    )


def test_score_every_variant_and_reject_partial_exports(tmp_path, monkeypatch):
    a, b, c = [1, 2, 3], [0, 1, 2], [2, 3, 4]
    save(tmp_path, [a, b])
    base = tmp_path / "baseline"
    base.mkdir()
    np.savez(base / "removed_voxels.npz", indices=[a])
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path)])
    with pytest.raises(ValueError, match="No baseline"):
        evaluate.main()
    save(base / "synthetic_E0", [a, b, b])
    save(base / "synthetic_E1", [a, c, c])
    evaluate.main()
    report = json.loads((tmp_path / "eval.json").read_text())["baseline"]
    assert set(report) == {"synthetic_E0", "synthetic_E1"}
    assert report["synthetic_E0"]["dice"] == 1.0
    assert report["synthetic_E0"]["hd95_mm"] == 0.0
    assert report["synthetic_E1"]["dice"] == 0.5
    assert report["synthetic_E1"]["hd95_mm"] == pytest.approx(0.95 * np.sqrt(14))
    assert report["synthetic_E1"]["extra_mm3"] == pytest.approx(6.0)
    assert report["synthetic_E1"]["missed_mm3"] == pytest.approx(6.0)
    save(tmp_path / "corrected", [a, b])
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path), "--corrected", str(tmp_path / "corrected")])
    evaluate.main()
    assert json.loads((tmp_path / "eval.json").read_text())["corrected"]["dice"] == 1.0
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path)])
    save(base / "other", [a], (1, 1, 1))
    with pytest.raises(ValueError, match="Grid mismatch"):
        evaluate.main()
    (base / "incomplete").mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        evaluate.main()
