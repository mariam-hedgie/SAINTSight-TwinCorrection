"""Remove camera misalignment before the cavities are compared.

A small error in camera_to_phantom shifts the whole cloud, and the cavity alignment would read
that shift as drill error. Bone that was never drilled shows the shift on its own, so the cloud
is first aligned there, with the cavity masked out.
"""


def undrilled(points_phantom, removed_phantom, margin_m=2e-3):
    """(N,) bool: True for points farther than margin_m from every removed voxel centre.

    removed_phantom is what the twin removed. The margin has to cover the expected drill error,
    because the real cavity is not exactly where the twin has it.
    """
    raise NotImplementedError


def align_undrilled(cloud_phantom, intact_surface_phantom, removed_phantom, margin_m=2e-3):
    """Correction for the whole cloud, estimated on undrilled bone only.

    Returns (T, uncertainty_m): 4 x 4 with x_aligned = R @ x + t, and one length for how well the
    cloud is aligned at the cavity. when_to_correct.py uses the uncertainty. A flat patch cannot
    fix the in-plane directions, and the uncertainty should show that.
    """
    raise NotImplementedError
