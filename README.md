# SAINTSight

SMARTS lab work on the SAINT surgical navigation system: microscope calibration, and
using stereo microscope point clouds to correct digital-twin drilling (MICCAI target).
Plan and deadlines: [wiki Project Plan](https://github.com/mariam-hedgie/SAINTSight-TwinCorrection/wiki/Project-Plan). Papers: [papers/references.md](papers/references.md).

## What gets installed

- **ROS 2 Jazzy**: message passing between the tracker, cameras and simulator. Ubuntu 24.04 only.
- **AMBF**: the lab's simulator (CHAI3D + Bullet + OpenGL), scenes defined in YAML.
- **volumetric_drilling (SAINT)**: AMBF plugin that loads the CT phantom as voxels and removes
  them where the drill touches. This is the digital twin.

## Folder layout

External code is cloned **next to** this repo, never inside it:

```
smarts_lab/
├── SAINTSight-TwinCorrection/   this repo
├── ros_ws/src/                  AMBF + SAINT (from deps/ros.repos)
├── python_tools/                nrrd_to_adf, Saint-analysis-utils, saint_phantoms
├── external/FoundationStereo/
└── OpencvCameraCalibration/     Juan's calibration repo
~/saint_build/                   build output + Python venv (Linux side)
```

## Setup

**1. Get Ubuntu 24.04**
- Native Linux: nothing to do.
- Windows (confirmed working by Valerie): `wsl --install -d Ubuntu-24.04` in PowerShell, then open Ubuntu. Work in the Linux
  home folder (`~`), not `/mnt/c`. Windows 11 shows the AMBF window automatically.
- Mac: follow [mac/README.md](mac/README.md), then skip to step 3.

**2. Clone** (Linux/WSL)
```bash
mkdir -p ~/smarts_lab && cd ~/smarts_lab
git clone https://github.com/mariam-hedgie/SAINTSight-TwinCorrection.git
cd SAINTSight-TwinCorrection
```

**3. Install ROS 2 and libraries** (once, asks for your password)
```bash
bash scripts/install_deps.sh
```

**4. Clone the external repos**
```bash
bash scripts/fetch_repos.sh
```
This checks out the exact commits pinned in `deps/ros.lock.repos` and `deps/tools.lock.repos`, so
everyone runs the same tested code, and it also moves existing clones to those commits.
To move to the newest commits of each repo's branch instead: `bash scripts/fetch_repos.sh --latest`,
rebuild, check the demo still runs, then `bash scripts/freeze_repos.sh` and commit the lock files.

**5. Build**
```bash
bash scripts/build.sh AMBF    # AMBF alone first (quicker to debug)
bash scripts/build.sh         # then everything
```

**6. Run demo** (voxel phantom + drill replaying recorded motion)
```bash
bash scripts/run_demo.sh
```
Press Enter in the left pane (AMBF) first, then the right pane. `Ctrl+b` then arrows switches panes; `Ctrl+b d` leaves.

**7. Replay a recorded experiment** (Juan's pilot data: real video + tracker data through SAINT)

Get the experiment folder from Juan (`assets_for_students` on his OneDrive) and put it in
`smarts lab/data/`, next to this repo, not inside it. Then, in the VM:
```bash
bash scripts/run_replay.sh ../data/<experiment>      # e.g. ../data/P1-with-assistance
```
It picks the recording with the largest rosbag (pass a recording name as a second argument to
choose another), fills in the data folder's `config/gui_config.yaml` for this machine (original
kept as `gui_config.yaml.orig`), and stops with the fix if something is missing (for example
`fetch_repos.sh --latest` + `build.sh` when `video_replay` isn't built, or `python3-pyqt5`).
1. Top pane: press Enter to open the SAINT GUI. **experiment output** is already filled in.
   Click **Create Launch && Registration Files**, **Create TF Config**, then **Run SAINT**.
2. When AMBF is up, press Enter in the middle pane (video), then the bottom pane (rosbag).
3. Quit: `Ctrl+C` in each pane, then `tmux kill-session -t replay_data`.

If the video stutters, copy the data to the VM's disk (`~/saint_data`) and pass that path instead.
Juan's instructions: `$SAINT_DIR/scripts/tmux/replay_data.md`.
