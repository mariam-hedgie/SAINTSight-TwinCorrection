"""Twin correction: align the measured cavity surface to the twin's cavity surface.

All points are in metres. Two estimators, compared in
experiments/correction_loop/compare_options.py:

  translation  point-to-point ICP, translation only (the correction-loop test)
  rigid        point-to-plane ICP, rotation and translation, skipping directions
               the cavity shape does not pin down

rigid is the default: it scored higher with the camera pose known or 0.5 mm off
(experiments/correction_loop/ALIGNMENT.md).

Both return (R, t) with twin ~= R @ measured + t. The corrected twin is the inverse
applied to the twin: x_corrected = R.T @ (x - t).

The measured cloud must already be in the phantom frame. Camera to phantom comes from
calibration (hand-eye and CT registration), never from the tracked drill tip.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TRIM = 0.9  # keep the closest 90% of matches


def translation_icp(measured, twin, iters=50):
    tree = cKDTree(twin)
    t = twin.mean(0) - measured.mean(0)
    for _ in range(iters):
        d, i = tree.query(measured + t)
        keep = d <= np.quantile(d, TRIM)
        new = (twin[i[keep]] - measured[keep]).mean(0)
        done = np.linalg.norm(new - t) < 1e-7
        t = new
        if done:
            break
    return np.eye(3), t


def surface_normals(points, k=12):
    near = points[cKDTree(points).query(points, k=k)[1]]
    centred = near - near.mean(1, keepdims=True)
    return np.linalg.eigh(centred.transpose(0, 2, 1) @ centred)[1][:, :, 0]


def rigid_icp(measured, twin, iters=50, min_eigen_ratio=0.01):
    tree = cKDTree(twin)
    normals = surface_normals(twin)
    centre = measured.mean(0)
    scale = np.linalg.norm(measured - centre, axis=1).mean()  # rotation in length units
    R, t = np.eye(3), np.zeros(3)
    start = translation_icp(measured, twin)[1]
    t = start.copy()
    for _ in range(iters):
        moved = measured @ R.T + t
        d, i = tree.query(moved)
        keep = d <= np.quantile(d, TRIM)
        p, q, n = moved[keep], twin[i[keep]], normals[i[keep]]
        pivot = p.mean(0)
        A = np.hstack([np.cross(p - pivot, n) / scale, n])
        b = np.einsum("ij,ij->i", q - p, n)
        w, V = np.linalg.eigh(A.T @ A)
        use = w > min_eigen_ratio * w[-1]
        x = V[:, use] @ ((V[:, use].T @ (A.T @ b)) / w[use])
        dR = Rotation.from_rotvec(x[:3] / scale).as_matrix()
        R, t = dR @ R, dR @ (t - pivot) + pivot + x[3:]
        if np.linalg.norm(x) < 1e-7:
            break
    return R, t


METHODS = {"translation": translation_icp, "rigid": rigid_icp}


def correct(baseline_removed_phantom, clouds_camera, drill_poses, context, method="rigid"):
    """Corrected removed voxel centres, (K, 3) in the phantom frame.

    context needs "twin_surface" and "camera_to_phantom" (4 x 4). This moves voxel
    centres. Re-running the simulator with a corrected trajectory is more faithful,
    because the removed volume also changes with the drill path.
    """
    T = np.asarray(context["camera_to_phantom"], float)
    measured = np.vstack([points for _, points in clouds_camera]) @ T[:3, :3].T + T[:3, 3]
    R, t = METHODS[method](measured, np.asarray(context["twin_surface"], float))
    return (np.asarray(baseline_removed_phantom, float) - t) @ R
