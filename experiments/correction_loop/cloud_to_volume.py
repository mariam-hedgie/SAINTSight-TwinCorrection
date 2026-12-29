"""Put the P1 stereo channel into the phantom volume frame and compare with the post-drill CT.

Run in WSL with a venv that has numpy, scipy, opencv, pynrrd and yaml. Inputs outside the repo:
~/saint_data/P1, ~/calib_out, ~/fs_out/late (stereo frames), ~/saint_runs/p1_align/tracker.npz
(from tracker_tips.py). Output goes to ~/saint_runs/p1_align/.

  python cloud_to_volume.py                              # frames from ~/fs_out
  python cloud_to_volume.py --frames DIR --out DIR       # one stereo method's frames
"""
import argparse, glob, itertools, json, os, sys
from pathlib import Path
import cv2, nrrd, numpy as np, yaml
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

repo = Path(__file__).resolve().parent
sys.path.insert(0, str(repo))
import real_cavity as rc

home = Path.home()
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frames", type=Path, default=home / "fs_out", help="searched for t0100.00 and t0228.00")
ap.add_argument("--out", type=Path, default=home / "saint_runs/p1_align", help="for channel_in_volume.npz")
args = ap.parse_args()
B = home / "saint_data/P1/Users/juan95/research/saint_project/experiments/digita-twin-analysis/organized_recordings/P1/with-assistance"
Y = yaml.safe_load((B / "phantom/PL10_D00_box_dental.seg.yaml").read_text())

def T(node):
    p, o = node["location"]["position"], node["location"]["orientation"]
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("xyz", [o["r"], o["p"], o["y"]]).as_matrix()
    M[:3, 3] = [p["x"], p["y"], p["z"]]
    M[:3, 3] *= 1000
    return M

vol = Y["VOLUME mastoidectomy_volume"]
W_V = T(Y[vol["parent"]]) @ T(vol)                      # volume (centred, mm) -> sim world (mm)
dims = np.array([vol["dimensions"][k] for k in "xyz"]) * 1000

d, h = nrrd.read(str(B / "ambf_models/replay_burr3.6_thr60_vgl/PL10_D01_ambf_vs_gt.seg.nrrd"))
names = [h[f"Segment{i}_Name"] for i in range(16)]
def seg(n):
    i = names.index(n)
    return d[int(h[f"Segment{i}_Layer"])] == int(h[f"Segment{i}_LabelValue"])
real = seg("gt_drilled_stone")
N = np.array(real.shape)
vox = dims / N

def world_to_vol(p):
    return (p - W_V[:3, 3]) @ W_V[:3, :3]

def grid_mm(flips, mask=real):
    idx = np.argwhere(mask)
    for a in flips:
        idx[:, a] = N[a] - 1 - idx[:, a]
    return -dims / 2 + (idx + 0.5) * vox

pose = json.loads((repo / "results/camera_pose.json").read_text())
R, t = np.array(pose["R_world_to_cam"]), np.array(pose["t_mm"])
U, _, Vt = np.linalg.svd(R); R = U @ Vt

# 1. Tracked tip while drilling must sit in the really drilled stone: picks the axis flips.
trk = np.load(home / "saint_runs/p1_align/tracker.npz")
times = np.arange(116, 224, 0.5) - 0.08
tip = np.stack([np.interp(times, trk["t"], trk["tip"][:, k] * 1000) for k in range(3)], 1)
tip_v = world_to_vol(tip)
res = []
for n in range(4):
    for flips in itertools.combinations(range(3), n):
        dist = cKDTree(grid_mm(flips)).query(tip_v)[0]
        res.append((float(np.median(dist)), float((dist < 1.8).mean()), flips))
res.sort()
print("tip to real removed stone: median mm, fraction within burr radius, flipped axes")
for r in res[:4]:
    print("  %.2f  %.2f  %s" % r)
flips = res[0][2]
cav = grid_mm(flips)

# 2. Stereo channel points.
calib = rc.read_calib(str(home / "calib_out"))
folders = {}
for p in glob.glob(str(args.frames / "**/disp.npy"), recursive=True):
    folders.setdefault(Path(p).parent.name, Path(p).parent)
ref_dir, end_dir = folders.get("t0100.00"), folders.get("t0228.00")
print("frames:", ref_dir, end_dir)
ri, _, _ = rc.analyse(ref_dir, calib)
p0, n, plate = ri.pop("_plane")
info, height, _ = rc.analyse(end_dir, calib, ref=dict(p0=p0, n=n, plate=plate))
p0e, ne, _ = info.pop("_plane")
low = ((np.nan_to_num(height) < -2) & (np.nan_to_num(height) > -12) & plate).astype(np.uint8)
low = cv2.morphologyEx(low, cv2.MORPH_OPEN, np.ones((3, 3)))
_, lab, st, _ = cv2.connectedComponentsWithStats(low)
ch = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
P = rc.xyz_map(calib, np.load(end_dir / "disp.npy"))
pts = world_to_vol((P[ch] - t) @ R)                      # camera -> world -> volume
pts = pts[np.isfinite(pts).all(1)]
kept = seg("gt_stone") & ~real
surface = real & binary_dilation(kept)                  # walls and floor, open top left out
surf = grid_mm(flips, surface)
print("overlap gt_stone/drilled voxels:", int((seg("gt_stone") & real).sum()), "surface voxels:", len(surf))
tree = cKDTree(surf)
dist = tree.query(pts)[0]
print("channel points %d: distance to real cavity wall/floor mm: median %.2f p90 %.2f" % (len(pts), np.median(dist), np.percentile(dist, 90)))

# 3. Best rigid translation of the cloud onto the CT cavity: size of the leftover pose error.
shift = np.zeros(3)
for _ in range(100):
    dd, i = tree.query(pts + shift)
    keep = dd <= np.quantile(dd, 0.9)
    shift = (surf[i[keep]] - pts[keep]).mean(0)
dd = tree.query(pts + shift)[0]
print("translation-only fit: shift (mm)", shift.round(2), "size %.2f, median after %.2f" % (np.linalg.norm(shift), np.median(dd)))
out = args.out
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "channel_in_volume.npz", points_mm=pts, flips=flips, W_V_mm=W_V, shift_mm=shift)
