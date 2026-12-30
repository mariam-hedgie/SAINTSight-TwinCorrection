"""Fixed-error fit on a stereo cloud: one pivot offset and one registration offset per window.

The estimator exists: experiments/fixed_error_fit/fit.py, nine parameters, millimetres, tested
on synthetic data. This file only prepares its inputs and converts its result:

  VoxelSurface   the `phantom` argument: signed distance to the bone in a CT volume
  label_cut      the `is_cut` argument, and the ambiguous points to leave out
  fit_offsets    calls fit.fit() and returns the offsets in metres

fit.py returns corrections. The error carried by the twin has the opposite sign.
"""


class VoxelSurface:
    """Signed distance to the surface of a voxel volume, in mm like fit.py.

    bone is an (I, J, K) bool array and voxel_mm the three voxel sizes. Points are (N, 3) in the
    phantom frame, in mm, with the origin at the volume centre.
    """

    def __init__(self, bone, voxel_mm):
        raise NotImplementedError

    def value(self, points_mm):
        """(N,) signed distance, negative inside bone."""
        raise NotImplementedError

    def grad(self, points_mm):
        """(N, 3) gradient of value()."""
        raise NotImplementedError


def label_cut(points, points_before, tolerance_m=0.3e-3):
    """Label each point by comparing it with the cloud taken before drilling.

    Both clouds are in the phantom frame, in metres. Returns (N,) int: 1 cut surface,
    0 untouched bone, -1 ambiguous (rims, tool, debris, or nothing nearby before drilling).
    """
    raise NotImplementedError


def fit_offsets(
    cloud_phantom, labels, drill_poses, pivot_marker_m, phantom_T_world, surface, burr_radius_mm
):
    """Fit the pivot and registration offsets over one window.

    drill_poses is (K, 7) W_T_marker in metres and xyzw, pivot_marker_m the nominal tip in the
    marker frame, phantom_T_world the nominal registration, surface a VoxelSurface.
    burr_radius_mm has no default on purpose: pass fit.SIMULATED_CUT_RADIUS (2.1) for cuts made in
    the simulator and fit.BURR_RADIUS (1.8) for real ones. The wrong one moves the pivot by 0.35 to
    0.4 mm.
    Returns a dict: pivot_error_m (3,), registration (4 x 4 correction), std (9,), unmeasured.
    """
    raise NotImplementedError
