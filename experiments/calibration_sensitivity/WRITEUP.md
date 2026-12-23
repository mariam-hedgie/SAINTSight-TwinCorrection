# How much does a 1 mm pivot calibration error change the drilled anatomy?

Simulation experiment on Juan's P1 drilling recording, run 2026-12-15 on Windows 11 with WSL2 (Ubuntu 24.04, ROS 2 Jazzy).

**Result:** shifting the pivot calibration by 1 mm drops the Dice score of the removed bone to 0.837. Repeating the same settings gives 0.996.

## The run

The real drilling, left microscope eye, the 30 s used here (shown at 3x):

![Real drilling in the microscope video](media/microscope.gif)

The same 30 s replayed in AMBF, default calibration on the left, pivot shifted 1 mm on the right (3x). In each, the left half is a CT cross-section and the right half is a slice seen from above. Red is the drill, blue and grey are material, black is empty.

Both slices follow the drill tip, so the shifted run cuts the phantom at a slightly different height. That is why the two top slices look so different: much of it is where the slice sits, not how much was removed. Use the figure and scores below to compare the runs.

![AMBF replay, default and shifted pivot](media/sim_replay.gif)

Where the two runs removed bone, seen from above:

![Removed bone in both runs](media/removed_difference.png)

## Results

| Comparison (removed bone) | Dice | Hausdorff | HD95 |
|---|---|---|---|
| default vs pivot +1 mm x | 0.837 | 1.16 mm | 0.78 mm |
| default vs default repeat | 0.996 | 0.35 mm | 0.00 mm |

| Run | Removed volume |
|---|---|
| default | 609.6 mm^3 |
| default repeat | 609.3 mm^3 |
| pivot +1 mm x | 498.1 mm^3 |

On the whole remaining anatomy the pivot error gives Dice 0.9985 and Hausdorff 1.16 mm. That looks near perfect only because most of the bone is never touched, so the removed bone is the score to read. Voxels are 0.35 mm. These match the files in `results/`. Physics timing is not deterministic, so reruns move slightly (an earlier run gave Dice 0.838, Hausdorff 1.11 mm).

## Other directions

The same clip with the pivot shifted 1 mm each way along each axis (marker frame), run 2026-12-16 in one session with its own default and repeat.

| Pivot shift | Removed volume | Change | Dice | Hausdorff | HD95 |
|---|---|---|---|---|---|
| +x | 498.9 mm^3 | -18% | 0.838 | 1.16 mm | 0.78 mm |
| -x | 725.2 mm^3 | +19% | 0.850 | 1.31 mm | 0.78 mm |
| +y | 491.0 mm^3 | -20% | 0.822 | 1.26 mm | 0.78 mm |
| -y | 733.6 mm^3 | +20% | 0.837 | 1.11 mm | 0.78 mm |
| +z | 740.5 mm^3 | +21% | 0.808 | 1.26 mm | 0.99 mm |
| -z | 481.1 mm^3 | -21% | 0.796 | 1.16 mm | 0.99 mm |
| repeat, no shift | 609.5 mm^3 | -0.1% | 0.994 | 0.35 mm | 0.00 mm |

Default removed 610.0 mm^3. All six shifts give Dice between 0.80 and 0.85, so the sensitivity is not special to +x. The sign of the volume change depends on the direction: +x, +y and -z remove less bone, the opposite shifts remove more. Scores and `seg.nrrd` files are in `results/directions/`.

## Half-size and combined-axis shifts

Same clip, run 2026-12-22 in a separate session, each scored against the default replay of the 2026-12-16 session (610.0 mm^3). One run each. Scores are in `results/shifts/`, commands in `run_shifts.sh`.

| Pivot shift (marker frame, mm) | Size | Removed volume | Dice | Hausdorff | HD95 |
|---|---|---|---|---|---|
| +x 0.5 | 0.5 | 553.9 mm^3 | 0.919 | 0.70 mm | 0.50 mm |
| -x 0.5 | 0.5 | 669.5 mm^3 | 0.922 | 1.05 mm | 0.50 mm |
| +y 0.5 | 0.5 | 546.1 mm^3 | 0.911 | 1.05 mm | 0.50 mm |
| -y 0.5 | 0.5 | 670.3 mm^3 | 0.915 | 0.70 mm | 0.50 mm |
| +z 0.5 | 0.5 | 675.5 mm^3 | 0.901 | 0.78 mm | 0.50 mm |
| -z 0.5 | 0.5 | 544.5 mm^3 | 0.897 | 0.78 mm | 0.50 mm |
| (+0.29, +0.29, +0.29) | 0.5 | 581.1 mm^3 | 0.897 | 0.99 mm | 0.50 mm |
| (+0.29, -0.29, +0.29) | 0.5 | 651.7 mm^3 | 0.924 | 0.70 mm | 0.50 mm |
| (+0.58, +0.58, +0.58) | 1.0 | 551.0 mm^3 | 0.794 | 1.26 mm | 1.05 mm |
| (+0.58, -0.58, +0.58) | 1.0 | 691.3 mm^3 | 0.850 | 1.11 mm | 0.78 mm |

- **Half the error, about half the Dice loss.** The six 0.5 mm axis shifts average Dice 0.911 (loss 0.089). The six 1 mm shifts above average 0.825 (loss 0.175). So over this range the Dice loss scales about linearly with the pivot error.
- **Combined shifts follow the size, not the mix.** The two 1 mm diagonal shifts give Dice 0.794 and 0.850, inside the 0.80 to 0.85 range of the single-axis shifts. Direction matters less than the total size.
- **The sign pattern holds** for the half-size runs: +x, +y and -z remove less bone, the opposite shifts remove more.
- **Limits:** one run each, and the repeat run gave Dice 0.994, so differences of a few hundredths between cases are within run-to-run spread. This is a different session from the six 1 mm runs.

## Method

1. **Clip.** Drilling starts 98.5 s into recording `20261014_175256`. The first dust shows in the video at about 98.75 s and the first groove at about 99 s. The video starts 0.03 s after the bag. The clip is 98.5 to 128.5 s of `/atracsys/drill_marker/measured_cp`.
2. **Default settings**, taken from Juan's own run: PL10 phantom, `config/tf_config_drill.yaml`, 4 mm drill model, 3.6 mm burr, voxel removal threshold 60.
3. **Changed setting:** +1 mm on x (marker frame) in the pivot calibration. This size is a test value, not a measured error.
4. **Volumes:** the plugin's `save_volume` service writes the voxels before and after each replay. Removed bone is before minus after.

**Check against Juan's result:** replaying the full 241 s recording with the default settings removed 63303 voxels, against 63468 in his `replay_burr3.6_thr60_vgl` output (Dice 0.996, HD95 0.00 mm).

## Data: where it goes

The shared files are too big for git (about 960 MB, and GitHub rejects files over 100 MB).

| What | Where | In git |
|---|---|---|
| Juan's zips and `replay_data.md` | `data/raw/` in this repo | No, ignored |
| Extracted recording | `~/saint_data/P1/` in WSL | No, can be re-extracted |
| Full run outputs (voxel slices, logs) | `~/saint_runs/` in WSL | No, can be re-run |
| Drilled `seg.nrrd` files and scores | `results/` next to this file | Small, safe to commit by size |

Only `data/raw/` cannot be regenerated, so keep a copy of the zips somewhere else too (the lab's shared drive, for example).

**The GitHub repo is public.** `media/` and `results/` come from Juan's recording and phantom, so ask him before pushing them.

## Commands

Open WSL from PowerShell:

```powershell
wsl -d Ubuntu
```

Everything below runs in that Ubuntu shell, in one session. It needs the SAINT workspace already built in `~/ros_ws` at the commits in `deps/ros.lock.repos`, plus `ffmpeg` and `xwininfo`. If your checkout is elsewhere, change `REPO`.

Load the environment:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros_ws/install/setup.bash
# pynrrd comes from the workspace venv; elsewhere, pip install pynrrd instead
export PYTHONPATH=$PYTHONPATH:$HOME/ros_ws/ws_python_env/lib/python3.12/site-packages
REPO=/mnt/c/Users/TheAn/Documents/GitHub/cv-for-surgery
cd $REPO/experiments/calibration_sensitivity
```

Extract the recording (once):

```bash
mkdir -p ~/saint_data/P1
python3 -I -m zipfile -e $REPO/data/raw/P1_with_assistance.zip ~/saint_data/P1
```

Set the paths:

```bash
E=$(dirname "$(find ~/saint_data/P1 -type d -name recordings | head -1)")
REF=$E/input_backup/PL10_D00_box_dental.seg.nrrd
RUN=~/saint_runs/P1_$(date +%Y%m%d_%H%M%S)
mkdir -p $RUN results
```

Clip the bag to the first 30 s of drilling:

```bash
python3 bag_to_csv.py $E/recordings/20261014_175256/rosbag $RUN/clip.csv --start 98.5 --duration 30
```

Replay three times. Each one opens the simulator, replays, saves the volume and closes it:

```bash
python3 run_replay.py $RUN/clip.csv $RUN/default --experiment $E
python3 run_replay.py $RUN/clip.csv $RUN/default_repeat --experiment $E
python3 run_replay.py $RUN/clip.csv $RUN/pivot_x1mm --experiment $E --pivot-offset-mm 1 0 0
```

Compare, and keep the scores and `seg.nrrd` files:

```bash
python3 compare_volumes.py $RUN/default $RUN/pivot_x1mm --reference $REF | tee results/default_vs_pivot_x1mm.txt
python3 compare_volumes.py $RUN/default $RUN/default_repeat --reference $REF | tee results/default_vs_repeat.txt
for r in default default_repeat pivot_x1mm; do
  cp $RUN/$r/drilled_anatomy.seg.nrrd results/$r.seg.nrrd
done
```

Rebuild the GIFs and figure (replays twice more while recording the simulator window):

```bash
bash make_media.sh $E $RUN
```

All six directions, after the three replays above (about one minute per run):

```bash
mkdir -p results/directions
for a in x y z; do
  for s in 1 -1; do
    case $a in x) v="$s 0 0";; y) v="0 $s 0";; z) v="0 0 $s";; esac
    n=pivot_$a$([ $s = 1 ] && echo +1mm || echo -1mm)
    python3 run_replay.py $RUN/clip.csv $RUN/dir/$n --experiment $E --pivot-offset-mm $v
    python3 compare_volumes.py $RUN/default $RUN/dir/$n --reference $REF | tee results/directions/default_vs_$n.txt
  done
done
python3 compare_volumes.py $RUN/default $RUN/default_repeat --reference $REF | tee results/directions/default_vs_default_repeat.txt
```

To try another error, change `--pivot-offset-mm X Y Z` and use a new output folder.

## What it took to get working

- **Juan's configs point at his computer.** `run_replay.py` writes a local copy of his `launch.yaml` with the paths replaced. The SAINT repo is not edited.
- **Saving volumes without the GUI.** The plugin's `save_volume` ROS service does it, so no keyboard shortcut is needed.
- **PNG slices do not match the CT axes.** One axis is flipped. `compare_volumes.py` finds the flip by matching the before snapshot to the pre-drill segmentation (Dice 1.0000).
- **WSL has no `unzip`** here, hence `python3 -m zipfile`.
- **Calling WSL from Git Bash mangles commands.** `wsl --` expands `$variables` too early and Git Bash rewrites `/mnt/c` paths. Working inside the Ubuntu shell avoids both.
- **The GIFs** come from `ffmpeg -f x11grab -window_id`, which can capture a single AMBF window under WSLg.

## Limits

- One 30 s clip. Error sizes of 0.5 and 1 mm only, each case run once. Combined-axis errors are two directions at two sizes.
- The two runs are compared with each other, not with the real drilled phantom. The 0.837 is not comparable to the 0.86 open-loop baseline.
- The simulator removes bone on any contact, spinning or not. The full replay removes some voxels around 57 s, before drilling starts.
- Only the pivot calibration can be changed. Touch-based registration would need an edited copy of the phantom file.
