"""Stereo pair -> 3D points in the left rectified camera frame (metres).

calib is the output of calibrate(), never the sealed truth.

`geometry` describes a rectified pair:
  f_px              focal length
  baseline_m        distance between the eyes
  cx_px, cy_px      principal point of the left rectified image
  doffs_px          cx_right - cx_left. Large for this microscope (about 492 px), so leaving it
                    out gives a wrong depth
  R_rect            3 x 3, x_rectified = R_rect @ x_left_camera

experiments/correction_loop/stereo_depth.py has the same steps for the P1 video, in millimetres
and with FoundationStereo on a GPU. It is a useful cross-check for rectify() and to_points().
"""


def rectify(left_bgr, right_bgr, calib):
    """Warp both images so that a point falls on the same row in each eye.

    Returns (left_rectified, right_rectified, geometry).
    """
    raise NotImplementedError


def disparity(left_rectified, right_rectified, search_px):
    """Disparity u_left - u_right in pixels, (H, W) float, NaN where there is no match.

    search_px is (lowest, highest). It can be negative: with doffs_px the disparity reaches
    zero at a finite distance.
    """
    raise NotImplementedError


def to_points(disparity_px, geometry):
    """(H, W) disparity -> (N, 3) points in metres. Pixels without a valid depth are dropped."""
    raise NotImplementedError


def reconstruct(left_bgr, right_bgr, calib, depth_range_m=(0.42, 0.50)):
    """Image pair -> (points, geometry). points is (N, 3) in the left rectified camera frame.

    depth_range_m sets the disparity search range.
    """
    raise NotImplementedError
