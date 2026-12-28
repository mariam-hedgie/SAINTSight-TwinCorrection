# Alignment: conventions and decisions

Mariam and Valerie. Drafted 2026-12-24, conventions agreed 2026-12-27.

## 1. Agreed conventions

| Item | Agreed |
|---|---|
| Units | Metres between modules. The older P1 scripts in this folder work in millimetres internally |
| Camera frame | Left rectified camera, +z away from the camera |
| Ground truth | Set of removed voxel indices |
| Metrics | Dice and HD95 on removed bone. Remaining-anatomy Dice is about 1 and says nothing |
| Pivot offsets | In the drill marker frame. Corrected = applied - estimated |
| P1 timing | Bag time = video time - 0.08 s |
| Phantom pose | Assumed fixed, stated as a limitation |

Checked: the sim spot test removed the predicted voxel, and P1 shows no axis flip between the
CT grid and the volume frame. In the sim, `volume_info` gives the pose in the parent body
(`phantom01_Anatomical_Origin`), so the parent's pose from the ADF is needed to reach world.

Still open: is the SAINT sim world the tower marker frame? (Juan)

## 2. Decided by test (2026-12-28)

`compare_options.py` corrects each E0 to E7 tracker trajectory of sim run fix01, re-runs AMBF
and scores removed-bone Dice against ground truth. Table: `results/compare_options.csv`.
Mean over the error variants that passed the run checks under both methods:

| Camera pose | Variants | Uncorrected | Translation ICP | Rigid point-to-plane ICP |
|---|---|---|---|---|
| Known exactly | 15 | 0.627 | 0.855 | **0.879** |
| Off by 0.5 mm | 15 | 0.627 | 0.749 | **0.770** |
| Estimated from the tracked tip | 14 | 0.619 | 0.627 | 0.619 |

- **Method:** rigid point-to-plane ICP, the default in `sim_data/twin_correction/correct_twin.py`.
- **Camera pose in the sim:** give the correction the true pose plus a set error. Never estimate
  it from the drill tip: the estimate absorbs the tracker error and the correction does nothing.
- With no tracker error (E0), correcting costs a little (0.969 to 0.95), and 0.5 mm of pose
  error costs a lot (to 0.80 to 0.82). The loop needs a rule for when not to correct.

Limits: one 5 s clip, one noise draw, one run per case. The "measured" cloud is the simulator's
own cavity with 0.2 mm noise, not stereo, and one correction is fitted to the whole clip after
the fact. The pose error was one 0.5 mm shift along (1,1,1), with no rotation. Freeplay size is
assumed. The drill sometimes sticks and fails the run checks; rerun those.

## 3. Still open

- **Static phantom assumption:** stated as a limitation. Testing it (adhesive markers,
  landmarks) is not planned.
- Start-jump fix: tested on WSL only, not on the Mac VM.
- Paper wording of the pose-limitation paragraph.
- Whether the sim cameras should copy the real microscope (baseline 26.5 mm, 1920x1080).
- How to score per segment and direction (the same offset costs very different Dice depending
  on channel direction).
