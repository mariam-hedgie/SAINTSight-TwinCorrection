"""Score previously saved AMBF detections, isolated from the image-only detector."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saintsim import bag
from saintsim.checks import settle_poses
from saintsim.landmarks import xyz
from saintsim.paths import SIM, external
from saintsim.poses_csv import read_timed
from saintsim.scoring import labels, truth
from scripts.check_burr import project_tip


def score(folder, samples, rig, stamps, poses, events, variant=None):
    """Score each eye at its nearest recorded GT marker stamp, within 10 ms."""
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    times, reference = read_timed(folder / "motion_true.csv")
    if (
        meta["mode"] != "gt"
        or not len(events)
        or len(stamps) != len(times)
        or not np.all(np.diff(stamps) > 0)
        or not np.allclose(poses, reference, atol=1e-8, rtol=0)
    ):
        raise ValueError("Cannot align GT bag poses, input motion and removal events")
    tf = yaml.safe_load((folder / "tf.yaml").read_text())
    tip = tf["TF marker_body-drill_tip"]["transformation"]
    body = tf["TF drill_tip-drill_body"]["transformation"]
    if np.any(np.asarray(xyz(body["position"])) != 0):
        raise ValueError("Burr centre differs from calibrated tip. Verify geometry before scoring.")

    def project(track):
        return project_tip(
            track, xyz(tip["position"]), rig, Path(meta["phantom"]), folder / "camera.yaml"
        )[0]

    clean = project(poses)
    prediction = clean
    result = {"phase_definition": "first to last voxel removal, proxy for contact", "unmatched": 0}
    if variant:
        ts, before = read_timed(variant / "sealed/pre_registration.csv")
        if not np.array_equal(ts, times):
            raise ValueError("Cannot align variant with reference times")
        prediction = project(before)
        result.update(variant=variant.name, **labels(truth(variant)))

    groups = {"before": [], "during": [], "after": []}
    for item in samples:
        seconds = np.array([item["left_s"], item["right_s"]])
        nearest = np.argmin(np.abs(np.asarray(stamps)[:, None] - seconds), axis=0)
        if np.max(abs(np.asarray(stamps)[nearest] - seconds)) > 0.01:
            result["unmatched"] += 1
            continue
        phase = (
            "before"
            if seconds.mean() < min(events)
            else "after"
            if seconds.mean() > max(events)
            else "during"
        )
        found = item["left_right_uv_px"]
        row = {
            "left_s": seconds[0],
            "right_s": seconds[1],
            "detected": found is not None,
            "left_right_uv_px": found,
        }
        if found is not None:
            for name, expected in (("true", clean), ("prediction", prediction)):
                error = np.linalg.norm(np.asarray(found) - expected[nearest, [0, 1]], axis=1)
                row[name + "_px"] = float(error.mean())
        groups[phase].append(row)
    for phase, rows in groups.items():
        accepted = [r for r in rows if r["detected"]]
        stats = {
            "pairs": len(rows),
            "accepted": len(accepted),
            "miss_rate": 1 - len(accepted) / len(rows) if rows else None,
        }
        for key in ["true_px", "prediction_px"]:
            stats["median_" + key] = (
                float(np.median([r[key] for r in accepted])) if accepted else None
            )
        result[phase] = stats
    result["samples"] = groups
    return result


def save_review(folder, topics, groups, output):
    """Sample up to three stereo pairs per outcome and phase, without tracker overlays."""
    import cv2

    selected = {}
    for phase in ("before", "during"):
        for accepted, outcome in [(True, "accepted"), (False, "missed")]:
            rows = [r for r in groups[phase] if r["detected"] == accepted]
            for index in np.linspace(0, len(rows) - 1, min(3, len(rows)), dtype=int):
                row = rows[index]
                key = row["left_s"], row["right_s"]
                selected[key] = (
                    f"synthetic_{phase}_{outcome}_{index}.png",
                    row["left_right_uv_px"],
                )
    if not selected:
        return
    stream = bag.read_messages(folder / "bag", list(topics["images"].values()))
    for tl, tr, left, right in bag.stereo_pairs(stream, topics):
        if (tl, tr) not in selected:
            continue
        name, uv = selected.pop((tl, tr))
        eyes = []
        for eye, msg in enumerate((left, right)):
            image = bag.image_to_numpy(msg)
            if image.ndim == 2 or image.shape[-1] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                image = image.copy()
            if uv is not None:
                cv2.drawMarker(
                    image,
                    tuple(np.rint(uv[eye]).astype(int)),
                    (0, 210, 255),
                    markerSize=18,
                    thickness=2,
                )
            eyes.append(image)
        if not cv2.imwrite(str(output / name), np.hstack(eyes)):
            raise OSError(name)
        if not selected:
            return
    raise ValueError("Review timestamps do not match the recorded stereo pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=external)
    ap.add_argument("detections", type=Path)
    ap.add_argument("output", type=external)
    ap.add_argument("--variant", type=str)
    ap.add_argument("--review", action="store_true", help="Save accepted and missed stereo samples")
    ap.add_argument("--rig", type=Path, default=SIM / "config/rig.yaml")
    ap.add_argument(
        "--verified",
        action="store_true",
        help="Plot only after manual centre, visibility, timing and eye-order checks",
    )
    args = ap.parse_args()
    folder = args.run_dir
    topics = yaml.safe_load((folder / "topics.yaml").read_text())
    stamps, poses = [], []
    for _, msg, _ in bag.read_messages(folder / "bag", [topics["drill_pose"]]):
        p, q = msg.pose.position, msg.pose.orientation
        stamps.append(bag.stamp_s(msg))
        poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    skip = settle_poses(folder)
    stamps, poses = stamps[skip:], poses[skip:]
    with np.load(folder / "gt/removed_voxels.npz") as data:
        events = data["event_stamp"][np.unique(data["event_id"])]
    detection = json.loads(args.detections.read_text())
    if detection.get("run_id") != folder.name:
        ap.error("Detection run ID must match the GT folder")
    variant = folder / "baseline" / args.variant if args.variant else None
    if variant and variant.resolve().parent != (folder / "baseline").resolve():
        ap.error("Invalid variant")
    result = score(
        folder,
        detection["samples"],
        yaml.safe_load(args.rig.read_text()),
        np.asarray(stamps),
        np.asarray(poses),
        events,
        variant,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "synthetic_burr_scores.json").write_text(json.dumps(result, indent=2))
    groups = result.pop("samples")
    print(json.dumps(result, indent=2))
    if args.review:
        save_review(folder, topics, groups, args.output)
    if not any(stats["detected"] for rows in groups.values() for stats in rows):
        return 1
    if args.verified:
        from saintsim.figures import plt, save

        fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
        for key, label in [
            ("true_px", "GT centre"),
            ("prediction_px", "Pre-registration prediction"),
        ]:
            if key == "prediction_px" and not variant:
                continue
            rows = [row for items in groups.values() for row in items if row["detected"]]
            ax.scatter(
                [r["left_s"] - stamps[0] for r in rows], [r[key] for r in rows], label=label, s=12
            )
        ax.axvspan(
            min(events) - stamps[0],
            max(events) - stamps[0],
            color="grey",
            alpha=0.12,
            label="Removal window",
        )
        title = "AMBF synthetic images • centre discrepancy"
        if result.get("freeplay_status"):
            title += "\nFreeplay: " + result["freeplay_status"]
        ax.set(xlabel="Elapsed time (s)", ylabel="Mean error across eyes (px)", title=title)
        ax.legend()
        save(fig, args.output, "tip_cv_ambf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
