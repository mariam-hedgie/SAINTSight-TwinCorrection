#!/usr/bin/env python3
"""Write seg.nrrd files for two replay runs and compare them (Dice, Hausdorff).

The main comparison is on the removed voxels (before minus after). The remaining
anatomy is reported too, but its Dice stays near 1 because drilling changes so
little of it. The output seg.nrrd files reuse the header of the pre-drill
segmentation, so they keep its segments and line up with the CT. Needs pynrrd.
"""
import argparse
import itertools
from pathlib import Path

import nrrd
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def load_stack(folder):
    """Occupancy indexed [x, y, z] from the plane00<z>.png slices."""
    files = sorted(Path(folder).glob("plane*.png"), key=lambda p: int(p.stem[5:]))
    if not files:
        raise SystemExit(f"No slices in {folder}")
    return np.stack([np.array(Image.open(f).convert("RGBA"))[..., 3].T > 127 for f in files], axis=2)


def dice_score(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else float("nan")


def find_flips(stack, reference):
    """The axis flips that best line the PNG stack up with the segmentation."""
    options = [c for n in range(4) for c in itertools.combinations(range(3), n)]
    best = max(options, key=lambda c: dice_score(np.flip(stack, c), reference))
    score = dice_score(np.flip(stack, best), reference)
    print(f"PNG stack to segmentation: flip axes {list(best)}, Dice {score:.4f}")
    if score < 0.97:
        raise SystemExit("PNG stack does not match the segmentation")
    return best


def surface_points(mask, spacing):
    return np.argwhere(mask & ~binary_erosion(mask)) * spacing


def compare(a, b, spacing):
    dice = dice_score(a, b)
    if not a.any() or not b.any():
        return dice, float("nan"), float("nan")
    pa, pb = surface_points(a, spacing), surface_points(b, spacing)
    d_ab = cKDTree(pb).query(pa)[0]
    d_ba = cKDTree(pa).query(pb)[0]
    return (dice, max(d_ab.max(), d_ba.max()),
            max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--reference", required=True, help="pre-drill .seg.nrrd of the phantom")
    args = ap.parse_args()

    ref, header = nrrd.read(args.reference)  # [layer, x, y, z]
    anatomy = (ref > 0).any(axis=0)
    spacing = np.linalg.norm(header["space directions"][-3:].astype(float), axis=1)  # mm

    removed, remaining, flips = [], [], None
    for run in map(Path, (args.run_a, args.run_b)):
        before = load_stack(run / "before")
        if flips is None:
            flips = find_flips(before, anatomy)
        before = np.flip(before, flips)
        after = np.flip(load_stack(run / "after"), flips)
        gone = anatomy & before & ~after
        nrrd.write(str(run / "drilled_anatomy.seg.nrrd"), ref * ~gone, header)
        print(f"{run.name}: removed {gone.sum()} voxels ({gone.sum() * spacing.prod():.1f} mm^3)")
        removed.append(gone)
        remaining.append(anatomy & ~gone)

    print(f"voxel spacing (mm): {np.round(spacing, 4)}")
    for label, (a, b) in (("removed bone", removed), ("remaining anatomy", remaining)):
        dice, hd, hd95 = compare(a, b, spacing)
        print(f"{label}: Dice {dice:.4f}, Hausdorff {hd:.3f} mm, HD95 {hd95:.3f} mm")


if __name__ == "__main__":
    main()
