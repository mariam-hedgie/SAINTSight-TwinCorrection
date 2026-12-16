# Does phantom shape change how the twin error behaves?

First look, 2026-12-16. One phantom (PL10), one session (Juan's P1, left route).

**Short answer:** yes. The same offset costs very different Dice depending on which way the channel runs, so a single Dice per session mixes pose error with route shape.

![Segments and errors](results/segments.png)

## The phantom

From the PL10 segmentations and Juan's `phantom_segmentation_tools` notes:

- A printed box with rectangular obstacles on the floor, filled with dental stone.
- Each box has a left and a right zigzag route between the obstacles. P1 drilled the left one.
- The channel is about 7 mm wide and 6 to 7 mm deep.
- The stone top is not flat (pour level and domed spots), and every pour differs.
- There are several printed versions (v01 to v04). Only PL10 data is used here.

## Method

The real cavity (post-drill CT) is compared with the simulated one (Juan's `replay_burr3.6_thr60_vgl` run). The route is split by hand into three straights (S1 to S3, running along y) and two legs that step sideways (T1, T2, running along z). "Height" is the direction into the stone.

## Results

| Segment | Sim / real volume | Dice | Best offset (height, y, z) mm | Dice after offset |
|---|---|---|---|---|
| S1 straight | 0.89 | 0.904 | 0, -0.70, -0.35 | 0.941 |
| T1 short jog | 0.88 | 0.920 | 0, -0.70, 0 | 0.950 |
| S2 straight | 0.93 | 0.938 | 0, -0.70, 0 | 0.945 |
| T2 cross leg | 0.90 | 0.872 | 0, -0.70, 0 | 0.932 |
| S3 straight | 0.93 | 0.935 | 0, 0, 0.35 | 0.940 |
| whole route | 0.91 | 0.912 | 0, -0.70, 0 | 0.933 |

1. **There is a sideways offset of about 0.7 mm along y.** Undrilled box and stone need no offset (`results/control.csv`), so it is not a CT alignment artifact. It points to the drill pose chain (tracker, pivot or registration), but this data cannot say which.
2. **The offset hurts where the channel runs across it.** T2 goes from 0.872 to 0.932 when corrected. S2 runs along it and barely changes (0.938 to 0.945).
3. **The sim removes 7 to 12% less than reality in every segment.** A shift does not explain this.

Shape alone, with the real cavity displaced by a known 1.05 mm and scored against itself (`results/offset_test.csv`):

| Segment | Height | y | z |
|---|---|---|---|
| S1 | 0.81 | 0.92 | 0.83 |
| T1 | 0.83 | 0.89 | 0.93 |
| S2 | 0.81 | 0.96 | 0.82 |
| T2 | 0.81 | 0.85 | 0.94 |
| S3 | 0.79 | 0.94 | 0.83 |

## What this means for the correction

- **Report error per segment and direction,** not only one Dice per session. Surface distance split into height, along-channel and across-channel would be clearer.
- **Straight channels hide along-channel error.** Matching a cavity point cloud to a straight segment can slide along it. Turns and end caps are what pin it down, so a correction should pool over a turn or lean on the box geometry.
- **Depth error matters most for Dice** because the cavity is shallow. It is also where stereo is usually weakest.

## Characterization to use for new phantoms

| Property | Why it could matter | Status |
|---|---|---|
| Channel direction changes (turns per cm) | Which pose errors the cavity shape constrains | Seen here |
| Channel width and depth | Dice sensitivity; how much the microscope sees of the floor | Sensitivity seen; visibility untested |
| Stone surface relief | Texture and shape for pose checks; uneven depth | Untested |
| Distance to obstacles and walls | Harder drilling material, forbidden-region contact | Untested |
| Route side and box version | Different geometry under the same protocol | Needs more data |

## Limits

- One phantom, one operator session, one replay setting. The pattern needs more sessions before it goes in the paper.
- Offsets are whole voxels (0.35 mm), translation only, no rotation.
- Segment boundaries are hand-placed for this route (`WAY` in `characterize.py`).
- The Dice of 0.91 here is one session and is not the 0.86 baseline over 8 sessions.

## Run

In WSL, from this folder, with the P1 zip extracted (see [the calibration writeup](../calibration_sensitivity/WRITEUP.md)):

```bash
B=$(find ~/saint_data/P1 -type d -name with-assistance | head -1)
PYTHONPATH=$HOME/ros_ws/ws_python_env/lib/python3.12/site-packages python3 characterize.py "$B" results
```

The repo is public and `results/` comes from Juan's data, so ask him before pushing.
