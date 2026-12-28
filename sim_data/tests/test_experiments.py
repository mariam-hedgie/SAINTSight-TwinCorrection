"""Mac verification of the synthetic matrix, paired draws and projection isolation."""

from collections import Counter

import numpy as np
import pytest
import yaml
from saintsim.experiments import plans
from saintsim.landmarks import load_landmarks
from saintsim.poses_csv import clip, read_timed
from twin_correction.tracker_error import perturb


def test_matrix_and_paired_draws(phantom):
    configs = dict(plans())
    assert len(configs) == 52
    assert Counter(c["experiment"]["number"] for c in configs.values()) == {
        1: 16,
        2: 12,
        3: 18,
        4: 6,
    }
    t, p = clip(*read_timed(phantom / "motions/atracsys_touching_surface.csv"), duration=5)
    grouped = {}
    offsets = []
    for name, c in configs.items():
        assert name.startswith("synthetic_")
        meta = c["experiment"]
        if meta["number"] == 2:
            offsets.append(tuple(c["pivot"]["offset_mm"]))
        if meta["number"] != 1:
            continue
        eid = meta["id"]
        sources = "".join(k[0] for k in ("pivot", "registration", "freeplay") if c[k]["enabled"])
        assert sources == ["", "p", "r", "f", "pr", "pf", "rf", "prf"][int(eid[1])]
        if "f" in sources:
            assert c["freeplay"]["model"] == "drift" and c["freeplay"]["size_mm"] == 1
        if "p" in sources:
            assert c["pivot"]["offset_mm"] == [1, 0, 0]
        if "r" in sources:
            assert (c["registration"]["count"], c["registration"]["sigma_mm"]) == (5, 1)
            c["registration"]["points"] = load_landmarks(phantom)
        c["trace"] = {}
        perturb(t, p, np.random.default_rng(meta["root_seed"]), c)
        trace = c["trace"]
        for key in ["offset_marker_m", "freeplay_w_m", "noise_w_m", "indices"]:
            if key in trace:
                group = (key, c["registration"]["seed"] if key in ("noise_w_m", "indices") else 0)
                np.testing.assert_array_equal(trace[key], grouped.setdefault(group, trace[key]))
    assert len({np.asarray(v).tobytes() for (k, _), v in grouped.items() if k == "noise_w_m"}) == 3
    assert set(offsets) == {tuple(axis * size) for axis in np.eye(3) for size in [-1, -0.5, 0.5, 1]}


def test_plan_files_and_shift_log(tmp_path, phantom, monkeypatch, capsys):
    import sys

    from saintsim.poses_csv import write_poses

    from scripts import apply_tracker_error, plan_experiments

    out = tmp_path / "configs"
    monkeypatch.setattr(sys, "argv", ["plan", str(out), "--run-id", "case"])
    plan_experiments.main()
    assert len(list(out.glob("*.yaml"))) == 52
    commands = capsys.readouterr().out
    assert "synthetic_E0" in commands and "synthetic_E7" in commands
    with pytest.raises(FileExistsError):
        plan_experiments.main()
    t, p = clip(*read_timed(phantom / "motions/atracsys_touching_surface.csv"), duration=5)
    original = tmp_path / "motion_true.csv"
    write_poses(original, p, t)
    for eid in ["E0", "E2", "E5", "E7"]:
        config = next(out.glob(f"synthetic_{eid}*.yaml"))
        folder = tmp_path / eid
        monkeypatch.setattr(
            sys,
            "argv",
            ["apply", str(original), str(folder / "motion_tracker.csv"), "--config", str(config)],
        )
        apply_tracker_error.main()
        log = yaml.safe_load((folder / "sealed/error_truth.yaml").read_text())
        assert log["experiment"]["id"] == eid
        assert (log["mean_tip_shift_mm"] > 0) == (eid != "E0")
        assert (log["registration_site_mm"] > 0) == (eid in ("E2", "E7"))
        assert "experiment" not in (folder / "settings.yaml").read_text()
    for a, b in [("E0", "E2"), ("E5", "E7")]:

        def raw(e):
            return (tmp_path / e / "sealed/pre_registration.csv").read_bytes()

        assert raw(a) == raw(b)
        assert (tmp_path / a / "motion_tracker.csv").read_bytes() != (
            tmp_path / b / "motion_tracker.csv"
        ).read_bytes()


def test_interactive_batch_refuses_overwrites_and_stops_on_failure(tmp_path, monkeypatch):
    import subprocess

    from scripts import run_variants

    baseline = tmp_path / "runs/test/baseline"
    configs = tmp_path / "configs"
    configs.mkdir()
    ids = ["synthetic_E1", "synthetic_E2_r22"]
    for name, cfg in plans():
        if name in ids:
            (configs / (name + ".yaml")).write_text(yaml.safe_dump(cfg))
    commands = []

    def invoke(command, check):
        assert check
        commands.append(command)
        if "baseline" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run_variants.subprocess, "run", invoke)
    with pytest.raises(ValueError, match="E0"):
        run_variants.run(tmp_path, "test", configs, ids)
    control = baseline / "synthetic_E0/gt"
    control.mkdir(parents=True)
    (control / "removed_voxels.npz").touch()
    with pytest.raises(subprocess.CalledProcessError):
        run_variants.run(tmp_path, "test", configs, ids)
    assert all(ids[1] not in str(cmd) for cmd in commands)
    (baseline / ids[1]).mkdir()
    with pytest.raises(FileExistsError):
        run_variants.run(tmp_path, "test", configs, ids)
