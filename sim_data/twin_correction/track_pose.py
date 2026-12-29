"""Camera pose while the microscope or the phantom moves, from intact bone only.

Match the frame to a keyframe with a known pose, estimate the motion in 3D, then refine on the
intact surface with ct_anchor.refine_on_surface(). Drilled bone and the tool are masked out,
because they change between frames.

A keyframe is a dict: image, points (H, W, 3) in its camera frame with NaN where depth is
missing, use (H, W) bool mask of intact bone, camera_to_phantom.
"""


def match_features(image, keyframe_image, use, keyframe_use):
    """Matched pixels between two images, inside both masks.

    Returns (M, 4): u, v in the image and u, v in the keyframe.
    """
    raise NotImplementedError


def estimate_motion(points_now, points_keyframe, tolerance_m=0.5e-3):
    """Rigid motion from matched 3D points, some of them wrong matches.

    Returns (keyframe_T_now, inliers): 4 x 4 in metres and an (M,) bool array.
    """
    raise NotImplementedError


def track_pose(frame, keyframe, intact_surface_phantom):
    """Pose of one frame. frame has the keys of a keyframe except camera_to_phantom.

    Returns (camera_to_phantom, quality), or (None, quality) if the match is too weak to use.
    quality is a dict with at least inliers and rms_m.
    """
    raise NotImplementedError
