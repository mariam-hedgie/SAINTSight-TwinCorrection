#!/usr/bin/env python3
"""SGBM, FoundationStereo and Fast-FoundationStereo on the same rectified P1 frames.

Run in WSL with ~/fs_venv, from this folder. Frames and disparities go to ~/p1_compare,
one folder per method, outside ~/fs_out (cloud_to_volume.py reads every disp.npy under
the folder it is given).

  python p1_compare.py frames                          # decode and rectify 100, 196, 228 s
  python p1_compare.py match sgbm_full sgbm_half       # CPU
  python p1_compare.py match foundation_half --fs-dir ../../../external/FoundationStereo \
      --ckpt ~/fs_weights/pretrained_models/23-51-11
  python p1_compare.py match fast_foundation_half fast_foundation_full \
      --ffs-dir ../../../external/Fast-FoundationStereo \
      --ffs-ckpt ~/ffs_weights/23-36-37/model_best_bp2_serialize.pth
  python p1_compare.py score                           # writes results/p1_compare.csv

Saved disp.npy is always half resolution in half-resolution pixels, which is what
real_cavity.py expects. Full-resolution results are shrunk and their values halved.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LOOP = HERE.parent / "correction_loop"
sys.path.insert(0, str(LOOP))

HOME = Path.home()
WORK = HOME / "p1_compare"
CALIB = HOME / "calib_out"
VIDEO = (HOME / "saint_data/P1/Users/juan95/research/saint_project/experiments/digita-twin-analysis/"
         "organized_recordings/P1/with-assistance/recordings/20261014_175256/stereo_microscope.mp4")
FIELDS = ("method", "frame_s", "status", "seconds", "coverage", "plate_coverage", "flat_noise_mm",
          "plane_std_mm", "channel_area_mm2", "channel_depth_mm", "ct_median_mm", "ct_p90_mm",
          "ct_shift_mm", "ct_median_after_shift_mm")
TIMES = (100, 196, 228)                     # 100 s is before drilling: plane reference
METHODS = ("sgbm_full", "sgbm_half", "foundation_half", "fast_foundation_half", "fast_foundation_full")


def folder(name, t):
    return WORK / name / f"t{t:07.2f}"


def frames():
    from stereo_depth import grab, read_calib, rectify
    calib = read_calib(CALIB)
    for t in TIMES:
        left, right = rectify(calib, *grab(VIDEO, t))
        d = folder("frames", t)
        d.mkdir(parents=True, exist_ok=True)
        for side, img in (("left", left), ("right", right)):
            cv2.imwrite(str(d / f"{side}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("wrote", d)


def gpu_load():
    """(utilisation %, memory MiB) before this process touches the GPU."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.split("\n")[0]
    return tuple(int(v) for v in out.split(","))


def matcher(name, a):
    """(f(left_rgb, right_rgb) -> disparity map, the scale its values are in)."""
    scale = 1.0 if name.endswith("_full") else 0.5
    if name.startswith("sgbm"):
        from compare import sgbm

        # sgbm() returns full-size maps in full-resolution pixels at either matching scale.
        return (lambda l, r: sgbm(l, r, scale)), 1.0       # same settings as compare.py
    if name.startswith("fast_"):
        import ffs
        net = ffs.load(a.ffs_dir, a.ffs_ckpt)
        return (lambda l, r: ffs.disparity(net, l, r, scale=scale)), scale
    import stereo_depth as S
    model = S.load_model(a.fs_dir, a.ckpt)
    return (lambda l, r: S.disparity(model, l, r, scale=scale)), scale


def to_half(disp, scale):
    """Map at `scale` with values in its own pixels -> half-size map in half-size pixels."""
    if scale == 0.5:
        return disp
    h, w = disp.shape
    return cv2.resize(disp, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) / 2


def match(a):
    # Read the load once: after the first model is loaded it would include this process.
    idle_needed = any(not m.startswith("sgbm") for m in a.methods)
    util, mem = gpu_load() if idle_needed else (0, 0)
    for name in a.methods:
        networked = not name.startswith("sgbm")
        busy = networked and (util > 10 or mem > 1500)
        if busy and not a.allow_busy:
            raise SystemExit(f"GPU is in use ({util}%, {mem} MiB). Wait, or pass --allow-busy (no times are saved).")
        run, scale = matcher(name, a)
        images = {t: [cv2.cvtColor(cv2.imread(str(folder("frames", t) / f"{s}.png")), cv2.COLOR_BGR2RGB)
                      for s in ("left", "right")] for t in TIMES}
        run(*images[TIMES[0]])                      # warm-up, not timed
        seconds = {}
        for t in TIMES:
            start = time.perf_counter()
            disp = run(*images[t])
            seconds[t] = time.perf_counter() - start
            d = folder(name, t)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "disp.npy", to_half(np.asarray(disp, np.float32), scale))
            cv2.imwrite(str(d / "left.png"), cv2.cvtColor(images[t][0], cv2.COLOR_RGB2BGR))
        if not busy:
            (WORK / name / "times.json").write_text(json.dumps(seconds))
        print(name, {t: round(s, 3) for t, s in seconds.items()}, "(GPU busy, not saved)" if busy else "")


def score():
    import real_cavity as rc
    calib = rc.read_calib(CALIB)
    rows = []
    for name in METHODS:
        if not all((folder(name, t) / "disp.npy").exists() for t in TIMES):
            print("skipping", name, "(no disparity yet)")
            continue
        try:
            ref, _, _ = rc.analyse(folder(name, TIMES[0]), calib)
            p0, n, plate = ref.pop("_plane")
            ref = dict(p0=p0, n=n, plate=plate)
        except ValueError:                          # no plane to be found in the reference frame
            ref = None
        times = WORK / name / "times.json"
        times = json.loads(times.read_text()) if times.exists() else {}
        run = subprocess.run([sys.executable, str(LOOP / "cloud_to_volume.py"), "--frames", str(WORK / name),
                              "--out", str(WORK / name / "align")], capture_output=True, text=True)
        dist = re.search(r"channel points (\d+): distance .*median ([\d.]+) p90 ([\d.]+)", run.stdout)
        fit = re.search(r"size ([\d.]+), median after ([\d.]+)", run.stdout)
        for t in TIMES:
            disp = np.load(folder(name, t) / "disp.npy")
            row = dict.fromkeys(FIELDS, "")
            row.update(method=name, frame_s=t, status="ok",
                       seconds=round(times[str(t)], 3) if str(t) in times else "",
                       coverage=round(float(((disp > 0) & np.isfinite(disp)).mean()), 4))
            try:
                if ref is None:
                    raise ValueError
                info, height, _ = rc.analyse(folder(name, t), calib, ref=ref, out=WORK / name / f"height_t{t}.png")
            except ValueError:
                row["status"] = "no stone plane found"
            else:
                info.pop("_plane")
                plate = ref["plate"]
                row.update(plate_coverage=round(float(np.isfinite(height)[plate].mean()), 4),
                           flat_noise_mm=round(info["flat_noise_mad"], 3) if "flat_noise_mad" in info else "",
                           plane_std_mm=round(info["plane_inliers_std"], 3),
                           channel_area_mm2=round(info.get("channel_area_mm2", 0.0), 1),
                           channel_depth_mm=round(info["channel_depth_median"], 2) if "channel_depth_median" in info else "")
            if t == TIMES[-1]:
                if dist and fit:
                    row.update(ct_median_mm=float(dist[2]), ct_p90_mm=float(dist[3]),
                               ct_shift_mm=float(fit[1]), ct_median_after_shift_mm=float(fit[2]))
            rows.append(row)
            print(row)
    out = HERE / "results" / "p1_compare.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frames")
    m = sub.add_parser("match")
    m.add_argument("methods", nargs="+", choices=METHODS)
    m.add_argument("--fs-dir")
    m.add_argument("--ckpt")
    m.add_argument("--ffs-dir")
    m.add_argument("--ffs-ckpt")
    m.add_argument("--allow-busy", action="store_true")
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "frames":
        frames()
    elif a.cmd == "match":
        match(a)
    else:
        score()


if __name__ == "__main__":
    main()
