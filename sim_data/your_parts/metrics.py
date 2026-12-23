"""YOUR PART: error metrics between a removed-voxel set and ground truth (phantom frame).

compare(pred, gt, voxel_size) -> dict[str, float]
  pred, gt: (N, 3) / (M, 3) voxel centres, phantom frame
  voxel_size: (3,) physical voxel size

Candidates: Dice / IoU on voxel occupancy, Chamfer and Hausdorff (95th pct) distance,
max over-drill depth beyond GT (safety-relevant), per-region errors.
"""


def compare(pred, gt, voxel_size):
    # YOUR PART
    raise NotImplementedError
