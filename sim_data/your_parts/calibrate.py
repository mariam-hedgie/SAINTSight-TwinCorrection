"""YOUR PART: stereo calibration from the sim ChArUco images.

calibrate(images_dir) -> dict with the same keys as sealed/camera_truth.yaml:
  image_size [w, h], K_left, K_right, D_left, D_right, R, T  (OpenCV convention, metres)

images_dir holds left_XXXX.png / right_XXXX.png like C2/data, so Juan's
OpencvCameraCalibration (read-only, ../OpencvCameraCalibration) can be pointed at it directly.
Board settings: sim_data/config/charuco.yaml.
"""


def calibrate(images_dir):
    # YOUR PART
    raise NotImplementedError
