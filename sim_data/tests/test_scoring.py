"""Week 1 compares the sets of removed volume indices on an identical grid."""

import json
import sys

import numpy as np
import pytest

from scripts import evaluate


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
    assert report["synthetic_E1"]["dice"] == 0.5
    assert report["synthetic_E1"]["extra_mm3"] == pytest.approx(6.0)
    assert report["synthetic_E1"]["missed_mm3"] == pytest.approx(6.0)
    save(base / "other", [a], (1, 1, 1))
    with pytest.raises(ValueError, match="Grid mismatch"):
        evaluate.main()
    (base / "incomplete").mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        evaluate.main()
