# Alignment before we merge: conventions and open decisions

For Mariam, from Valerie. 2026-12-24. Context: Mariam's `week1-sim` branch (sim pipeline, `sim_data/`) and Valerie's `correction-loop` branch (real P1 video, `experiments/correction_loop/`). They merge cleanly (no shared files), but they do not yet agree on frames, units or who owns which step. Nothing below is decided; every row marked "check" is unverified.

## 1. Conventions side by side

| Item | `week1-sim` (Mariam) | `correction-loop` (Valerie) | Agree on |
|---|---|---|---|
| Units | metres | millimetres (tracker poses converted from m) | one unit at module boundaries |
| Volume frame | centred on its own origin: `centre = -dims/2 + (i + 0.5) * dims / count` (`saintsim/voxels.py`, marked "CHECK") | NRRD index frame: `index * 0.35 mm`, space origin 0, LPS header. Simulator output vs CT PNG stack needs a flip on axis 1 (`compare_volumes.py`) | one mapping, verified with a one-voxel test |
| Ground truth | removed voxel centres in the phantom frame, from `voxels_removed` events | removed bone = before minus after, from saved segmentations | same definition of "removed" |
| Metric | Dice, Chamfer, Hausdorff candidates in `your_parts/metrics.py` (stub) | Dice and Hausdorff of removed bone. Remaining-anatomy Dice is about 1 and uninformative. Replay repeat Dice 0.994 is the run-to-run ceiling | which metrics go in the paper |
| Camera frame | left camera, metres (`reconstruct` stub) | left rectified camera, mm, +z away from the camera | rectified or raw, units |
| Camera to phantom | unknown to the pipeline; sealed truth for validation only | provisional, from the drill tip: about 1.4 mm rms, shares the pivot error. No hand-eye data exists | how the sim provides it (see 2.4) |
| Sim world | not stated | probably the tower marker frame (unconfirmed) | confirm |
| Video vs bag time | not stated | bag = video + offset. Scan peaks near -0.10 s, sign unverified | confirm sign and value |
| Pivot sign | `pivot.offset_mm` in `tracker_error.yaml`, marker body frame | `--pivot-offset-mm` is a marker-frame vector. Corrected offset = applied - estimated | same sign and frame |
| Phantom pose | `CLAUDE.md`: nothing tracks the phantom, rigid fixation not confirmed | assumed fixed in the tracker frame (registration_output.json, pointer registration) | state the assumption in the paper |
| Baseline Dice | 0.86 removed from `CLAUDE.md` | 0.86 only quoted from the task; trajectories and scoring script still with Juan | cite nothing until Juan sends them |

## 2. Decisions to make

1. **Split of the work.** `your_parts/` stubs (calibrate, reconstruct, correct_twin, metrics) overlap what exists on `correction-loop`.
   - Done there: ChArUco calibration re-run (f 9493.5 px, baseline 26.5 mm, rms 0.85 px), FoundationStereo stereo depth, translation ICP correction loop, noise and bias sweeps.
   - Option A: two tracks. The sim path (yours) and the real P1 path (mine) share one interface.
   - Option B: my code becomes the implementation behind your stubs, adapted to metres and the phantom frame.
   - Needed: one method for the paper.
2. **Merge order.** Proposal: `week1-sim` first, then I rebase `correction-loop` (`git fetch origin; git rebase origin/main`). Needed: when your PR goes up.
3. **Voxel mapping.** Someone runs the one-voxel test from `DESIGN.md` "Open checks". Until then neither frame is trustworthy for putting clouds in the volume. Proposal: you own it (you know the plugin side); I adapt.
4. **Camera to phantom in the sim.** Options: (a) give the correction code the true pose plus a controlled pose error, (b) estimate it. My result says a rigid bias above about 0.8 mm cancels the benefit, so (a) with an error sweep is the cleanest way to show how much pose error the method tolerates.
5. **Static phantom assumption.** Is it a limitation we state, or do we test it (adhesive markers, landmarks)?

## 3. What I need from you

- Tracker error model values: pivot error size, noise on 1, 3 and 5 landmarks, freeplay (1.5 mm in the plan). All sigmas in `tracker_error.yaml` are `null`.
- Frame and timing conventions in section 1 that are blank on your side.
- Ground-truth voxels from your first sim run (baseline, error and GT modes), with the voxel mapping used.
- A review of my PR, and your call on `find_camera_move.py` (committed in #3, untested; I did not write it).

## 4. What I can give you

- The real-data findings (`experiments/correction_loop/README.md`):
  - Closed loop on a simulated cavity: Dice 0.80 to 0.85 rises to 0.94 to 0.98 after correction, for 1 mm pivot errors.
  - The real channel is clearly visible in the FoundationStereo cloud: 185 mm2, median depth 5.2 mm (nominal 6 to 7), flat-stone noise 0.1 to 0.3 mm.
  - Rigid cloud bias of 0.5 mm leaves 0.63 to 0.77 mm of a 1 mm error (0.35 with no bias); 1.0 mm leaves 1.1 to 1.5 mm.
  - Camera pose from the tip is provisional; a hand-eye capture with Farouk's rig is what removes the floor.
- Calibration values, scripts to run FoundationStereo on a video, and the Jacobian fit.

## 5. Not decided yet, for later

- Paper wording of the pose-limitation paragraph.
- Whether the sim cameras should copy the real microscope (baseline 26.5 mm, 1920x1080) or stay at 50 mm separation.
- How to score per segment and direction (phantom_shape finding: the same offset costs very different Dice depending on channel direction).
