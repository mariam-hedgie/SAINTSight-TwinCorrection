# SAINT bone removal against a swept capsule

Does "everything within 1.8 mm of the burr centre path" remove the same bone as SAINT?
Run `fix01` (no added error, 3 s hold, all `check_run.py` checks pass, largest drill lag
1.44 mm), 2026-12-29. Voxels are 0.35 mm. Only voxels that were bone in the `before`
snapshot (after the hold) count. Extra and missed are relative to SAINT: extra is in the
capsule only, missed is in SAINT only.

| Comparison | radius, mm | Dice | HD95, mm | volume, mm3 | extra, mm3 | missed, mm3 |
|---|---|---|---|---|---|---|
| SAINT | | | | 72.8 | | |
| capsule, commanded path | 1.80 | 0.803 | 0.49 | 48.9 | 0.0 | 24.0 |
| capsule, commanded path, best radius | 2.05 | 0.966 | 0.35 | 71.5 | 1.8 | 3.1 |
| capsule, actual burr path | 1.80 | 0.761 | 0.49 | 44.8 | 0.0 | 28.0 |
| capsule, actual burr path, best radius | 2.10 | 0.978 | 0.35 | 72.2 | 1.3 | 1.8 |
| SAINT, same motion again (`fix02`) | | 0.969 | 0.35 | 75.7 | 3.8 | 0.9 |

![cross-section](results/cross_section.png)

## Reading it

- **Almost all of the difference is the removal model.** A 1.8 mm capsule misses a shell about
  one voxel thick, a third of what SAINT removes (24 of 72.8 mm3).
- SAINT behaves like a burr of about 2.1 mm radius. With that radius on the actual path, the
  capsule agrees with SAINT as well as SAINT agrees with itself.
- A likely reason is that the simulator removes every voxel the 1.8 mm sphere touches, and
  voxels have size, so centres up to about 1.8 + 0.3 mm go. This fits the numbers but was not
  tested in the plugin.
- **Lag is a small part.** The commanded path (what a twin model would get) and the actual path
  differ by at most 1.44 mm, and at the best radius give Dice 0.966 and 0.978.
- The capsule used by the fixed-error fit (`fixed_error_fit/fit.py`, radius 1.8) is therefore
  about 0.3 mm smaller than SAINT's cut. A fit to simulated cut surfaces would see that as bias.

## Limits

One 5 s motion and one voxel size. The best radius was chosen on the same data it is scored on.
The shell is about one voxel, so it should change with voxel size.

`run01`, from before the 3 s hold, is not suitable: the drill jumps 23 mm at the start and two
runs of it agree only to Dice 0.61.

## Command

WSL, from this folder. `fix01/gt` was made with `export_gt.py` on a copy of the run.

```bash
python3 compare_capsule.py ~/removal_model/fix01 \
    --phantom ~/ros_ws/src/saint/volumetric_drilling_saint/resources/ros2_test_assets/phantom01/phantom01.yaml \
    --repeat ~/saint_runs/sim/runs/fix02
```
