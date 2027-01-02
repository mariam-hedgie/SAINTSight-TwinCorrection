"""Voxel-set comparisons on the same phantom grid, and burr tip error."""

import numpy as np
import yaml
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .experiments import PROVISIONAL


def variants(gt):
    paths = sorted(path for path in (gt / "baseline").glob("*") if path.is_dir())
    if not paths:
        raise ValueError(f"No baseline variants under {gt}/baseline/<variant>/gt")
    missing = [str(p) for p in paths if not (p / "gt/removed_voxels.npz").is_file()]
    if missing:
        raise ValueError("Missing removed_voxels.npz for " + ", ".join(missing))
    return paths


def load_grid(folder):
    with np.load(folder / "gt/removed_voxels.npz") as data:
        idx = data["indices"]
        count = data["volume_count"]
        dims = data["volume_dims"]
    if (
        count.shape != (3,)
        or dims.shape != (3,)
        or not np.isfinite([count, dims]).all()
        or np.any(count <= 0)
        or np.any(dims <= 0)
        or idx.ndim != 2
        or idx.shape[1] != 3
        or not np.issubdtype(idx.dtype, np.integer)
        or np.any(idx < 0)
        or np.any(idx >= count)
    ):
        raise ValueError(f"Invalid voxel grid in {folder}")
    return set(map(tuple, idx)), count, 1000 * dims / count


def _surface_mm(indices, mm):
    """Surface voxel centres in a common grid frame, using six face neighbours."""
    points = np.asarray(list(indices), dtype=np.intp)
    # Crop to the removal, then restore the origin before measuring distances.
    origin = points.min(axis=0)
    local = points - origin
    mask = np.zeros(local.max(axis=0) + 1, dtype=bool)
    mask[tuple(local.T)] = True
    return (np.argwhere(mask & ~binary_erosion(mask)) + origin) * mm


def _hd95_mm(a, b, mm):
    """Match calibration_sensitivity/compare_volumes.py on removed bone."""
    if not b:
        return float("nan")
    pa, pb = _surface_mm(a, mm), _surface_mm(b, mm)
    ab = cKDTree(pb).query(pa)[0]
    ba = cKDTree(pa).query(pb)[0]
    return float(max(np.percentile(ab, 95), np.percentile(ba, 95)))


def compare_grids(reference, other):
    a, count, mm = reference
    b, shape, voxel = other
    if not np.array_equal(count, shape) or not np.allclose(mm, voxel, rtol=1e-7, atol=0):
        raise ValueError("Grid mismatch")
    if not a:
        raise ValueError("Empty ground truth")
    volume = float(np.prod(mm))
    return {
        "dice": 2 * len(a & b) / (len(a) + len(b)),
        "hd95_mm": _hd95_mm(a, b, mm),
        "removed_voxels": len(b),
        "removed_mm3": len(b) * volume,
        "extra_mm3": len(b - a) * volume,
        "missed_mm3": len(a - b) * volume,
    }


def tip_error(inferred_m, true_m):
    """Distance between the inferred and true burr centre, over the poses of a run.

    Both are (N, 3) in metres, in one frame, row i of each at the same time. Returns mm.
    """
    a, b = np.asarray(inferred_m, float), np.asarray(true_m, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError("Expected two matching (N, 3) arrays of burr centres")
    if not np.isfinite([a, b]).all():
        raise ValueError("Burr centres must be finite")
    error = 1000 * np.linalg.norm(a - b, axis=1)
    return {
        "tip_median_mm": float(np.median(error)),
        "tip_p95_mm": float(np.percentile(error, 95)),
        "tip_poses": len(error),
    }


def labels(settings):
    exp = settings.get("experiment", {})
    sources = settings.get("sources", [])
    return {
        "experiment_id": exp.get("id", ""),
        "experiment_number": exp.get("number", ""),
        "error_kind": settings.get("kind", "synthetic" if sources else "reference"),
        "registration_seed": settings.get("config", {}).get("registration", {}).get("seed", "")
        if "registration" in sources
        else "",
        "freeplay_status": PROVISIONAL if "freeplay" in sources else "",
    }


def truth(folder):
    path = folder / "sealed/error_truth.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else {}
