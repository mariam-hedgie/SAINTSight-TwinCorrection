#!/usr/bin/env python3
"""Disparity for one frame of the side-by-side stereo microscope video (FoundationStereo).

Run with the fs_venv Python (torch + CUDA). Does not edit external/FoundationStereo.
The video is 3840x1080: left eye in the left half, right eye in the right half.
Writes left.png, right.png, disp.npy and vis.png to out_dir.

  python stereo_depth.py VIDEO OUT_DIR --time 110 --fs-dir ../../../external/FoundationStereo --ckpt ~/fs_weights/pretrained_models/23-51-11
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def grab(video, seconds):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(seconds * cap.get(cv2.CAP_PROP_FPS)))
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"No frame at {seconds} s")
    w = frame.shape[1] // 2
    return cv2.cvtColor(frame[:, :w], cv2.COLOR_BGR2RGB), cv2.cvtColor(frame[:, w:], cv2.COLOR_BGR2RGB)


def read_calib(folder):
    """Rectification maps and depth parameters from left.yaml / right.yaml (Juan's calibration output)."""
    import yaml
    cams = {}
    for side in ("left", "right"):
        c = yaml.safe_load(open(Path(folder).expanduser() / f"{side}.yaml"))
        m = lambda k: np.array(c[k]["data"], float).reshape(c[k]["rows"], c[k]["cols"])
        cams[side] = dict(K=m("camera_matrix"), D=m("distortion_coefficients").ravel(),
                          R=m("rectification_matrix"), P=m("projection_matrix"),
                          size=(c["image_width"], c["image_height"]))
    L, R = cams["left"], cams["right"]
    f = L["P"][0, 0]
    return dict(cams=cams, f=f, baseline_mm=-R["P"][0, 3] / R["P"][0, 0] * 1000.0,
                doffs=R["P"][0, 2] - L["P"][0, 2], cx=L["P"][0, 2], cy=L["P"][1, 2])


def rectify(calib, left, right):
    out = []
    for side, img in (("left", left), ("right", right)):
        c = calib["cams"][side]
        m1, m2 = cv2.initUndistortRectifyMap(c["K"], c["D"], c["R"], c["P"], c["size"], cv2.CV_32FC1)
        out.append(cv2.remap(img, m1, m2, cv2.INTER_LINEAR))
    return out


def to_cloud(calib, disp_full, rgb):
    """Left-rectified camera frame, mm. Z = f B / (d + d_offs), disparity in full-resolution pixels."""
    h, w = disp_full.shape
    z = calib["f"] * calib["baseline_mm"] / (disp_full + calib["doffs"])
    ok = (disp_full > 0) & np.isfinite(z) & (z > 0)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - calib["cx"]) * z / calib["f"]
    y = (v - calib["cy"]) * z / calib["f"]
    return np.stack([x, y, z], -1)[ok], rgb[ok]


def load_model(fs_dir, ckpt_dir):
    sys.path.insert(0, str(fs_dir))
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    ckpt_dir = Path(ckpt_dir).expanduser()
    cfg = OmegaConf.load(ckpt_dir / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    model = FoundationStereo(cfg)
    # weights_only stays on; only numpy scalars are allowed on top of tensors.
    # The file names numpy.core, which numpy 2 renamed numpy._core, so give the old name explicitly.
    scalar = np._core.multiarray.scalar
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    import collections
    import typing
    allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("f8")), DictConfig, ListConfig,
               ContainerMetadata, Metadata, AnyNode, collections.defaultdict, typing.Any, dict, list, int, float, str, bool, tuple, set]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(ckpt_dir / "model_best_bp2.pth", weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval()


@torch.no_grad()
def disparity(model, left, right, iters=32, scale=1.0, fs_dir=None):
    from core.utils.utils import InputPadder
    if scale != 1:
        left = cv2.resize(left, None, fx=scale, fy=scale)
        right = cv2.resize(right, None, fx=scale, fy=scale)
    H, W = left.shape[:2]
    a = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
    b = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
    pad = InputPadder(a.shape, divis_by=32, force_square=False)
    a, b = pad.pad(a, b)
    with torch.autocast("cuda", enabled=True):
        d = model.forward(a, b, iters=iters, test_mode=True)
    return pad.unpad(d.float()).cpu().numpy().reshape(H, W)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--time", type=float, default=110.0, help="seconds into the video")
    ap.add_argument("--fs-dir", required=True)
    ap.add_argument("--ckpt", required=True, help="folder with cfg.yaml and model_best_bp2.pth")
    ap.add_argument("--scale", type=float, default=0.5, help="downscale before inference (<=1)")
    ap.add_argument("--calib", help="folder with left.yaml and right.yaml; rectifies and writes cloud.npz (mm)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    left, right = grab(a.video, a.time)
    calib = read_calib(a.calib) if a.calib else None
    if calib:
        left, right = rectify(calib, left, right)
        print(f"f {calib['f']:.1f} px, baseline {calib['baseline_mm']:.2f} mm, d_offs {calib['doffs']:.1f} px")
    cv2.imwrite(str(out / "left.png"), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "right.png"), cv2.cvtColor(right, cv2.COLOR_RGB2BGR))
    model = load_model(a.fs_dir, a.ckpt)
    disp = disparity(model, left, right, scale=a.scale)
    np.save(out / "disp.npy", disp)
    if calib:
        full = cv2.resize(disp / a.scale, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)
        xyz, rgb = to_cloud(calib, full, left)
        np.savez_compressed(out / "cloud.npz", xyz_mm=xyz.astype(np.float32), rgb=rgb)
        z = xyz[:, 2]
        print(f"{len(z)} points, depth mm: 1% {np.percentile(z, 1):.0f}, median {np.median(z):.0f}, 99% {np.percentile(z, 99):.0f}")
    v = np.clip(disp / max(np.percentile(disp, 99), 1e-6), 0, 1)
    vis = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    small = cv2.resize(cv2.cvtColor(left, cv2.COLOR_RGB2BGR), (disp.shape[1], disp.shape[0]))
    cv2.imwrite(str(out / "vis.png"), np.concatenate([small, vis], axis=1))
    print(f"disparity {disp.shape}, range {disp.min():.1f} to {disp.max():.1f} px, saved to {out}")


if __name__ == "__main__":
    main()
