"""Stereo calibration from the sim ChArUco images.

images_dir holds left_XXXX.png / right_XXXX.png, written by scripts/export_calib_images.py.
`board` is the content of sim_data/config/charuco.yaml. The camera parameters are unknown here:
use only the images, the board and the image size.

A view is (points_board, pixels) for one image: (N, 3) corners on the board in metres, with
z = 0, and the matching (N, 2) pixels.

cv2.calibrateCamera can stop far from the answer when the board points are in metres. On exact
pixels from this rig it stayed near its starting focal length, 5% off, and converged once the
same points were given in millimetres. Convert inside, and return T in metres.
"""


def detect_corners(image, board):
    """Find the ChArUco corners in one image.

    Returns (ids, pixels): (N,) corner numbers and (N, 2) sub-pixel positions. Both are empty
    if the board is not found.
    """
    raise NotImplementedError


def calibrate_eye(views, image_size):
    """Intrinsics of one eye from its views. image_size is [w, h] in pixels.

    Returns (K, D, rms_px): 3 x 3 matrix, 5 distortion coefficients, reprojection error.
    """
    raise NotImplementedError


def calibrate_pair(left_views, right_views, left, right, image_size):
    """Pose of the right camera relative to the left.

    left_views[i] and right_views[i] show the same board pose and list the same corners in the
    same order. left and right are (K, D) of each eye.
    Returns (R, T, rms_px) with x_right = R @ x_left + T, T in metres.
    """
    raise NotImplementedError


def calibrate(images_dir, board):
    """Full calibration of one image folder.

    Returns a dict with the keys of sealed/camera_truth.yaml: image_size [w, h], K_left,
    K_right, D_left, D_right, R, T. Values are plain lists, so the dict can be saved as YAML
    and scored with scripts/evaluate.py --calib. Decide which pairs to leave out, and report it.
    """
    raise NotImplementedError
