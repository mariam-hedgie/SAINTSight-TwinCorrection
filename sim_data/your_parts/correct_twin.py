"""YOUR PART: twin correction, the paper's method.

correct(baseline_removed_phantom, clouds_camera, drill_poses, context) -> (M, 3)
  baseline_removed_phantom: (K, 3) removed voxel centres from run B (tracker-only twin)
  clouds_camera: list of (stamp, (N, 3) points in the left camera frame)
  drill_poses:   (T, 8) stamp + tracker marker pose, as the twin saw it
  context: dict with voxel size, volume info, and your camera->phantom estimate
  returns corrected removed voxel centres in the phantom frame

Note: camera->phantom is unknown to the pipeline too (it would come from hand-eye
calibration + CT registration on the bench). Decide how the sim provides or estimates it.
"""


def correct(baseline_removed_phantom, clouds_camera, drill_poses, context):
    # YOUR PART
    raise NotImplementedError
