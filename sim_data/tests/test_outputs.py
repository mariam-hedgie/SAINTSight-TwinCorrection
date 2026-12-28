"""Synthetic bags, snapshots and figure inputs. No ROS needed."""

import csv
from pathlib import Path
from types import SimpleNamespace as Obj

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

SIM = Path(__file__).resolve().parents[1]
T = yaml.safe_load((SIM / "config/topics.yaml").read_text())


def image_msg(t):
    return Obj(
        header=Obj(stamp=Obj(sec=int(t), nanosec=round((t - int(t)) * 1e9))),
        width=20,
        height=10,
        step=60,
        data=bytes(600),
        encoding="rgb8",
    )


def snapshots(folder):
    for name in ("before", "after"):
        (folder / name).mkdir()
        for k in range(3):
            a = np.zeros((6, 8, 4), np.uint8)
            if name == "before" and k == 2:
                a[4, 3, 3] = 255
            Image.fromarray(a).save(folder / name / f"plane00{k}.png")


def test_check(tmp_path):
    from saintsim.checks import check

    snapshots(tmp_path)
    rows = []
    for topic in [*T["images"].values(), T["drill_pose"]]:
        rows.extend([(topic, image_msg(t), 0) for t in [10, 11, 12]])
    volume = image_msg(9)
    volume.voxel_count = [8, 6, 3]
    event = image_msg(11)
    event.indices = [Obj(x=3, y=1, z=2)]
    event.colors = [Obj(r=1, g=1, b=1)]
    rows.extend([(T["volume_info"], volume, 0), (T["voxels_removed"], event, 0)])
    assert check(tmp_path, "gt", T, rows)
    event.indices[0].y = 4
    assert not check(tmp_path, "gt", T, rows)
    event.indices[0].y = 1
    event.header = image_msg(13).header
    assert not check(tmp_path, "gt", T, rows)
    event.header = image_msg(11).header
    assert not check(tmp_path, "gt", T, rows + [("/other/CameraInfo", image_msg(12), 0)])
    assert not check(tmp_path, "gt", T, rows[3:])


def test_pairs():
    from saintsim.bag import stereo_pairs

    l, r = T["images"].values()
    rows = [
        (l, image_msg(1.1), 0),
        (l, image_msg(1.5), 0),
        (r, image_msg(1.501), 0),
        (l, image_msg(1.999), 0),
        (r, image_msg(2.001), 0),
        (r, image_msg(2.5), 0),
        (l, image_msg(2.499), 0),
    ]
    pairs = list(stereo_pairs(rows, T, 0.005))
    assert len(pairs) == 3 and pairs[0][0] == pytest.approx(1.5)


def test_figures(tmp_path, phantom):
    from saintsim.charuco import make_texture
    from saintsim.figures import make_figures
    from saintsim.poses_csv import write_poses
    from saintsim.voxels import write_ply

    gt, repeat, spot, calib, out = [
        tmp_path / k for k in ("a", "repeat", "spot", "calib", "figures")
    ]
    base = gt / "baseline/pivot"
    rows = np.tile([0.0, 0, 0, 0, 0, 0, 1], (3, 1))
    for folder in [gt, repeat, spot, base]:
        d = folder / "gt"
        d.mkdir(parents=True)
        idx = np.array([[3, 1, 2]] if folder != base else [[3, 1, 2], [2, 1, 2]])
        np.savez(
            d / "removed_voxels.npz",
            indices=idx,
            volume_count=[8, 6, 3],
            volume_dims=[0.008, 0.006, 0.003],
            points_phantom=(idx + 0.5 - [4, 3, 1.5]) * 0.001,
        )
        (folder / "meta.yaml").write_text(
            yaml.safe_dump(
                {
                    "burr_diameter_mm": 3.6,
                    "voxel_removal_threshold": 60,
                    "mode": "baseline" if folder == base else "gt",
                    "settings": {"seed": 42, "sources": ["pivot"]} if folder == base else {},
                }
            )
        )
        (folder / "tf.yaml").write_bytes((phantom / "motions/tf_config.yaml").read_bytes())
        if folder == base:
            (folder / "sealed").mkdir()
            (folder / "sealed/error_truth.yaml").write_text(
                "seed: 42\nsources: [pivot]\nexperiment: {number: 1, id: E1}\n"
            )
            write_poses(folder / "motion_tracker.csv", rows + [0.001, 0, 0, 0, 0, 0, 0])
        else:
            write_poses(folder / "motion_true.csv", rows)
    snapshots(spot)
    write_ply(spot / "gt/removed_cumulative.ply", np.array([[-0.0005, -0.0015, 0.001]]))
    for name in ("left", "right"):
        Image.new("RGB", (320, 180), "gray").save(gt / "gt" / (name + ".png"))
    cfg = yaml.safe_load((SIM / "config/charuco.yaml").read_text())
    make_texture(cfg, calib / "images/left_0000.png")
    (calib / "charuco.yaml").write_text(yaml.safe_dump(cfg))
    make_figures(out, gt, repeat, calib, spot, [3, 1, 2])
    for stem in [
        "stereo_pair",
        "charuco_detected",
        "one_voxel",
        "removed_gt_vs_baseline",
        "error_model",
        "experiment1",
    ]:
        assert cv2.imread(str(out / (stem + ".png"))).shape[1] >= 1200
    with (out / "numbers.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results) == 3 and float(results[1]["dice"]) == 1
    assert results[2]["seed"] == "42"
    assert float(results[2]["dice"]) == pytest.approx(2 / 3)
    assert float(results[2]["mean_tip_shift_mm"]) == pytest.approx(1)
    assert results[2]["experiment_id"] == "E1"
    assert float(results[2]["extra_mm3"]) == pytest.approx(1)
    assert float(results[2]["missed_mm3"]) == 0
    assert float(results[2]["registration_site_mm"]) == 0


def test_timing_and_export(monkeypatch, tmp_path):
    import runpy
    import sys

    from saintsim import bag
    from scripts.publish_poses import schedule

    t = np.array([10.0, 10.012, 10.023])
    seconds, rows = schedule(t, 0)
    np.testing.assert_allclose(seconds, [0, 0.012, 0.023])
    np.testing.assert_array_equal(rows, [0, 1, 2])
    assert schedule(t, 1)[1].tolist() == [0] * 100 + [1] * 100 + [2] * 100
    (tmp_path / "topics.yaml").write_text(yaml.safe_dump(T))
    (tmp_path / "meta.yaml").write_text("mode: gt")
    (tmp_path / "charuco.yaml").write_text("calib_sequence: {hold_s: 1.0}")
    volume = image_msg(0)
    volume.voxel_count = [8, 6, 3]
    volume.dimensions = [0.008, 0.006, 0.003]
    volume.pose = Obj(position=Obj(x=0, y=0, z=0), orientation=Obj(x=0, y=0, z=0, w=1))
    event = image_msg(11)
    event.indices = [Obj(x=3, y=1, z=2)]
    event.colors = [Obj(r=1, g=1, b=1)]
    items = [(T["volume_info"], volume, 0), (T["voxels_removed"], event, 0)]
    for i in (10, 11):
        change = image_msg(i)
        change.pose = i
        items.append((T["board_pose"], change, 0))
        for name in T["images"].values():
            items.append((name, image_msg(i + 0.5), 0))
    monkeypatch.setattr(
        bag, "read_messages", lambda path, topics: (x for x in items if x[0] in topics)
    )
    for name in ("export_gt.py", "export_calib_images.py"):
        monkeypatch.setattr(sys, "argv", [name, str(tmp_path)])
        runpy.run_path(str(SIM / "scripts" / name), run_name="__main__")
    assert len(list((tmp_path / "images").glob("*.png"))) == 4
    assert (tmp_path / "gt/right.png").is_file()
    with np.load(tmp_path / "gt/removed_voxels.npz") as data:
        np.testing.assert_allclose(data["points_phantom"], [[-0.0005, -0.0015, 0.001]])


def test_settle_removals_are_ignored(tmp_path):
    from saintsim.checks import check

    snapshots(tmp_path)
    (tmp_path / "meta.yaml").write_text("settle_s: 3.0\n")
    rows = [(topic, image_msg(t), 0) for topic in T["images"].values() for t in [10, 11, 12]]
    rows.extend((T["drill_pose"], image_msg(t), 0) for t in [7, 10, 12])
    volume = image_msg(9)
    volume.voxel_count = [8, 6, 3]
    rows.append((T["volume_info"], volume, 0))
    for t, x in [(8, 0), (11, 3)]:  # the first is the jump to the start pose
        event = image_msg(t)
        event.indices = [Obj(x=x, y=1, z=2)]
        rows.append((T["voxels_removed"], event, 0))

    def physics_log(lag):
        lines = ["wall_s,removed,tip_err_mm", "1,4,23", "2,0,0", f"4,1,{lag}", "5,0,0.1", "6,"]
        (tmp_path / "physics_log.csv").write_text("\n".join(lines))

    assert not check(tmp_path, "gt", T, rows)  # no physics log
    physics_log(22.9)  # stuck during the motion
    assert not check(tmp_path, "gt", T, rows)
    physics_log(1.9)  # the 23 mm before the motion starts does not count
    assert check(tmp_path, "gt", T, rows)
    (tmp_path / "meta.yaml").unlink()
    assert not check(tmp_path, "gt", T, rows)


def test_camera_checks():
    from saintsim.checks import camera_matches

    truth = {"image_size": [1920, 1080], "K_left": [[9523.0, 0, 960], [0, 9523.0, 540], [0, 0, 1]]}
    msg = Obj(width=1920, height=1080, k=np.ravel(truth["K_left"]))
    assert camera_matches(msg, truth, "left")
    msg.k[2] = 0.0
    assert not camera_matches(msg, truth, "left")


def test_check_command(tmp_path, monkeypatch):
    import sys

    from scripts import check_run

    meta = {"mode": "calib", "camera_info_topics": list(T["camera_info"].values())}
    (tmp_path / "meta.yaml").write_text(yaml.safe_dump(meta))
    (tmp_path / "topics.yaml").write_text(yaml.safe_dump(T))
    (tmp_path / "sealed/camera_info").mkdir(parents=True)
    truth = {"image_size": [20, 10], "K_left": np.eye(3).tolist(), "K_right": np.eye(3).tolist()}
    (tmp_path / "sealed/camera_truth.yaml").write_text(yaml.safe_dump(truth))
    rows = [
        (name, image_msg(i), 0) for name in [T["board_pose"], *T["images"].values()] for i in (1, 2)
    ]
    side = [
        (name, Obj(k=np.eye(3).ravel(), width=20, height=10), 0)
        for name in meta["camera_info_topics"]
    ]
    monkeypatch.setattr(
        check_run, "read_messages", lambda path: rows if path.name == "bag" else side
    )
    monkeypatch.setattr(sys, "argv", ["check_run.py", str(tmp_path)])
    assert check_run.main() == 0
    monkeypatch.setattr(sys, "argv", ["check_run.py", str(tmp_path), "--camera-only"])

    def separate_only(path):
        assert path.name == "camera_info"
        return side

    monkeypatch.setattr(check_run, "read_messages", separate_only)
    assert check_run.main() == 0
    side.pop()
    assert check_run.main() == 1
    monkeypatch.setattr(sys, "argv", ["check_run.py", str(tmp_path)])
    assert check_run.main() == 1


def test_mac_plot_uses_all_conditions_without_claiming_dice(tmp_path):
    from saintsim.experiments import plans
    from saintsim.figures import experiment_plots
    from saintsim.scoring import labels

    rows, shifts = [], {}
    for name, cfg in plans():
        if cfg["experiment"]["number"] == 1:
            info = labels(
                {
                    "experiment": cfg["experiment"],
                    "config": cfg,
                    "sources": [k for k in cfg if cfg[k].get("enabled")],
                }
            )
            rows.append(dict(info, run=name))
            shifts[name] = [0, 1]
    assert len(rows) == 16
    experiment_plots(tmp_path, [0, 1], rows, shifts)
    assert (tmp_path / "error_model.png").is_file()
    assert not (tmp_path / "experiment1.png").exists()
