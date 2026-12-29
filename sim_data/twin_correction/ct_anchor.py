"""First camera pose relative to the CT, before any drilling.

A landmark fit gives the start and the intact bone surface refines it. Both functions return
camera_to_phantom, 4 x 4 in metres. The tracked drill tip is never used here, because it carries
the error to be corrected.

Existing pieces: the least-squares rigid fit in tracker_error.py and the point-to-plane ICP in
correct_twin.py.
"""


def fit_landmarks(points_camera, points_phantom):
    """Rigid fit of matched landmarks, two (N, 3) arrays with N >= 3 and not on one line."""
    raise NotImplementedError


def refine_on_surface(cloud_camera, surface_phantom, start):
    """Refine camera_to_phantom by aligning the stereo cloud to the intact CT surface.

    start comes from fit_landmarks(). The cloud covers only part of the surface and can contain
    points that belong to the tool or the background.
    """
    raise NotImplementedError


def target_errors(camera_to_phantom, points_camera, points_phantom):
    """Distance in metres at each held-out point, (N,). Use points left out of the fit."""
    raise NotImplementedError
