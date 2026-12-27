"""Check the microscope burr cue on synthetic images, a rectified pair or a GT bag."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim import bag
from saintsim.burr import detect_pair
from saintsim.charuco import camera_pose_from_cpf
from saintsim.landmarks import volume_pose, xyz
from saintsim.paths import PHANTOM, SIM
from saintsim.poses_csv import clip, read_timed


def project_tip(poses, marker_point, rig, phantom_adf, camera):
    """Scorer only. Use W marker poses before any synthetic registration adjustment."""
    rotation = Rotation.from_quat(poses[:, 3:])
    world_from_volume = volume_pose(phantom_adf)
    eye, forward, up, _ = camera_pose_from_cpf(camera)
    camera_axes = np.column_stack([np.cross(forward, up), -up, forward])
    k = rig["intrinsics"]
    f = k["fy_px"]

    world = poses[:, :3] + rotation.apply(marker_point)
    volume = (world - world_from_volume[:3, 3]) @ world_from_volume[:3, :3]
    camera = (volume - eye) @ camera_axes
    if (camera[:, 2] <= 0).any():
        raise ValueError("Tip behind camera")
    scale = f / camera[:, 2]
    left = camera[:, :2] * scale[:, None] + [k["cx_left_px"], k["cy_px"]]
    right = left.copy()
    right[:, 0] += k["cx_right_px"] - k["cx_left_px"] - rig["stereo"]["baseline_m"] * scale
    return np.stack([left, right], axis=1), scale


def projected_path(rig, phantom, diameter_mm):
    """Evaluation only. Project the nominal pivot and a +1 mm marker-x bias into both eyes."""
    motions = phantom / "motions"
    t, poses = clip(*read_timed(motions / "atracsys_touching_surface.csv"), duration=5)
    tf = yaml.safe_load((motions / "tf_config.yaml").read_text())
    pivot = np.array(xyz(tf["TF marker_body-drill_tip"]["transformation"]["position"]))

    def project(point):
        return project_tip(
            poses, point, rig, phantom / "phantom01.yaml", SIM / "config/microscope_view.yaml"
        )

    clean, scale = project(pivot)
    biased, _ = project(pivot + [0.001, 0, 0])
    return t - t[0], clean, biased, scale * diameter_mm / 2000


def _draw(rig, uv, radius):
    """Ideal silhouette with a grey shaft. No simulated tissue, lighting or contact."""
    frame = np.full((rig["image"]["height"], rig["image"]["width"]), 200, np.uint8)
    x, y = np.rint(uv).astype(int)
    cv2.line(frame, (x, y), (x + 200, y - 150), 100, 15)
    cv2.circle(frame, (x, y), round(radius), 0, -1, cv2.LINE_AA)
    return frame


def synthetic_check(rig, phantom, diameter_mm, stride=1):
    """Compare the same image measurements with clean and biased tracker predictions."""
    t, clean, biased, radii = projected_path(rig, phantom, diameter_mm)
    clean_errors, bias_errors = [], []
    indices = range(0, len(t), stride)
    for i in indices:
        left, right = (_draw(rig, uv, radii[i]) for uv in clean[i])
        found = detect_pair(left, right, rig, diameter_mm)
        if found is not None:
            clean_errors.extend(np.linalg.norm(found - clean[i], axis=1))
            bias_errors.extend(np.linalg.norm(found - biased[i], axis=1))
    return {
        "source": "synthetic images, phantom01 motion, first 5 s",
        "pairs": len(indices),
        "accepted": len(clean_errors) // 2,
        "median_clean_px": float(np.median(clean_errors)) if clean_errors else None,
        "median_bias_px": float(np.median(bias_errors)) if bias_errors else None,
    }


def check_bag(folder, rig):
    """Use only simulator image topics. Count accepted pairs, not verified detections."""
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    if meta["mode"] != "gt":
        raise ValueError("Use a GT run with stereo images")
    topics = yaml.safe_load((folder / "topics.yaml").read_text())
    rows = bag.read_messages(folder / "bag", list(topics["images"].values()))
    samples = []
    accepted = 0
    for tl, tr, left, right in bag.stereo_pairs(rows, topics):
        found = detect_pair(
            bag.image_to_numpy(left), bag.image_to_numpy(right), rig, meta["burr_diameter_mm"]
        )
        accepted += int(found is not None)
        samples.append(
            {
                "left_s": tl,
                "right_s": tr,
                "left_right_uv_px": None if found is None else found.tolist(),
            }
        )
    return {"run_id": folder.name, "pairs": len(samples), "accepted": accepted, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--pair", type=Path, nargs=2, metavar=("LEFT", "RIGHT"))
    mode.add_argument("--gt-run", type=Path, help="GT run folder, requires ROS 2")
    parser.add_argument("--rig", type=Path, default=SIM / "config/rig.yaml")
    parser.add_argument("--diameter-mm", type=float, default=3.6)
    args = parser.parse_args()
    rig = yaml.safe_load(args.rig.read_text())
    if args.gt_run:
        result = check_bag(args.gt_run, rig)
        print(json.dumps(result))
        return int(not result["accepted"])
    if args.synthetic:
        result = synthetic_check(rig, PHANTOM, args.diameter_mm)
        print(json.dumps(result, indent=2))
        return int(result["accepted"] != result["pairs"])
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in args.pair]
    if any(im is None for im in images):
        parser.error("Unable to read both images")
    found = detect_pair(*images, rig, args.diameter_mm)
    print(json.dumps({"left_right_uv_px": found.tolist() if found is not None else None}))
    return int(found is None)


if __name__ == "__main__":
    sys.exit(main())
