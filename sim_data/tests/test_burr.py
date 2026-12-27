"""Isolation checks for the simulated microscope's 2D burr-centre experiment."""

import cv2
import numpy as np
import pytest
import yaml
from saintsim import bag
from saintsim.burr import detect_pair
from saintsim.paths import SIM
from scripts.check_burr import check_bag, projected_path, synthetic_check

RIG = yaml.safe_load((SIM / "config/rig.yaml").read_text())


def eye(x, y=500, radius=37):
    image = np.full((1080, 1920), 180, np.uint8)
    cv2.circle(image, (x, y), radius, 0, -1)
    return image


def test_pair_needs_no_tracker_and_checks_the_stereo_offset():
    left, right = eye(900), eye(849)
    left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    np.testing.assert_allclose(detect_pair(left, right, RIG, 3.6), [[900, 500], [849, 500]])
    # Raw disparity can be negative when the principal points differ.
    assert detect_pair(eye(900, radius=32), eye(922, radius=32), RIG, 3.6) is not None
    # Dark spots that are much too small for this disparity are not a match.
    assert detect_pair(eye(900, radius=27), eye(849, radius=27), RIG, 3.6) is None


def test_rejects_occluded_misaligned_and_ambiguous_pairs():
    left = eye(900)
    assert detect_pair(left, eye(849, 520), RIG, 3.6) is None
    assert detect_pair(left, eye(10), RIG, 3.6) is None
    right = eye(849)
    right[:, :849] = 180
    assert detect_pair(left, right, RIG, 3.6) is None
    assert (
        detect_pair(
            np.minimum(left, eye(1200, 700)), np.minimum(eye(849), eye(1149, 700)), RIG, 3.6
        )
        is None
    )
    with pytest.raises(ValueError, match="resolution"):
        detect_pair(left, right[::2], RIG, 3.6)


def test_short_clip_with_known_pivot_bias(phantom):
    times, clean, biased, radii = projected_path(RIG, phantom, 3.6)
    assert len(times) == 500 and times[-1] < 5
    assert clean.shape == biased.shape == (500, 2, 2)
    disparity = clean[:, 0, 0] - clean[:, 1, 0]
    assert 50 < disparity.min() < disparity.max() < 90
    assert np.all((radii > 35) & (radii < 41))
    assert np.allclose(clean[:, 0, 1], clean[:, 1, 1])
    assert not np.allclose(clean, biased)
    result = synthetic_check(RIG, phantom, 3.6, stride=100)
    assert result["accepted"] == result["pairs"] == 5
    assert result["median_clean_px"] < 1
    assert result["median_bias_px"] > 1


def test_bag_reports_missed_frames_without_tracker_data(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "meta.yaml").write_text("mode: gt\nburr_diameter_mm: 3.6\n")
    (tmp_path / "topics.yaml").write_text("images: {left: L, right: R}\n")
    (tmp_path / "bag").mkdir()

    def message(img, sec):
        stamp = SimpleNamespace(sec=sec, nanosec=0)
        return SimpleNamespace(
            header=SimpleNamespace(stamp=stamp),
            data=img.tobytes(),
            width=1920,
            height=1080,
            encoding="mono8",
            step=1920,
        )

    def messages(path, topics):
        assert path == tmp_path / "bag" and set(topics) == {"L", "R"}
        for i, right in enumerate([eye(849), eye(849, 530)]):
            yield "L", message(eye(900), i), 0
            yield "R", message(right, i), 0

    monkeypatch.setattr(bag, "read_messages", messages)
    result = check_bag(tmp_path, RIG)
    assert result["pairs"] == 2 and result["accepted"] == 1


def test_scoring_excludes_phantom_error_and_checks_time(tmp_path, phantom):
    from shutil import copyfile

    from saintsim.paths import SIM
    from saintsim.poses_csv import clip, read_timed, write_poses
    from scripts.score_burr import score

    t, p = clip(*read_timed(phantom / "motions/atracsys_touching_surface.csv"), duration=5)
    write_poses(tmp_path / "motion_true.csv", p, t)
    copyfile(phantom / "motions/tf_config.yaml", tmp_path / "tf.yaml")
    copyfile(SIM / "config/microscope_view.yaml", tmp_path / "camera.yaml")
    (tmp_path / "meta.yaml").write_text(
        yaml.safe_dump({"phantom": str(phantom / "phantom01.yaml"), "mode": "gt"})
    )
    ref = projected_path(RIG, phantom, 3.6)[1]
    samples = [
        {
            "left_s": 10 + t[i],
            "right_s": 10 + t[i],
            "left_right_uv_px": ref[i].tolist() if i != 101 else None,
        }
        for i in (0, 100, 101)
    ]
    variant = tmp_path / "baseline/synthetic_E2_r22"
    (variant / "sealed").mkdir(parents=True)
    write_poses(variant / "sealed/pre_registration.csv", p, t)
    write_poses(variant / "motion_tracker.csv", p + [0, 0.005, 0, 0, 0, 0, 0], t)
    result = score(tmp_path, samples, RIG, t + 10, p, [11, 11.01], variant)
    assert result["before"]["miss_rate"] == 0
    assert result["during"]["miss_rate"] == 0.5
    assert result["during"]["median_prediction_px"] < 1e-7
    assert result["before"]["median_true_px"] < 1e-7
    with pytest.raises(ValueError, match="align"):
        score(tmp_path, samples, RIG, t + 10, p[::-1], [11], variant)


def test_review_saves_both_eyes_for_hits_and_misses(tmp_path, monkeypatch):
    from scripts.score_burr import save_review

    topics = {"images": {"left": "L", "right": "R"}}
    groups = {
        phase: [
            {
                "left_s": i,
                "right_s": i,
                "detected": i % 2 == 0,
                "left_right_uv_px": [[900, 500], [849, 500]] if i % 2 == 0 else None,
            }
            for i in (start, start + 1)
        ]
        for phase, start in [("before", 1), ("during", 3)]
    }
    pairs = [(i, i, eye(900), eye(849)) for i in range(1, 5)]
    monkeypatch.setattr(bag, "read_messages", lambda path, names: pairs)
    monkeypatch.setattr(bag, "stereo_pairs", lambda stream, config: stream)
    monkeypatch.setattr(bag, "image_to_numpy", lambda image: image)
    save_review(tmp_path, topics, groups, tmp_path)
    for phase in groups:
        for outcome in ["accepted", "missed"]:
            files = list(tmp_path.glob(f"synthetic_{phase}_{outcome}_*.png"))
            assert len(files) == 1
            assert cv2.imread(str(files[0])).shape == (1080, 3840, 3)
