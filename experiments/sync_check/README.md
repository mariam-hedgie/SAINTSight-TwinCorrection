# Time offset between tracker and camera

Both functions in `sync.py` return camera time minus tracker time, from one back-and-forth
tool motion seen by both. Positions may be 1D or 3D, in different frames, with either sign.

- `correlate`: both on one 2 ms grid, normalised, cross-correlated over +-0.5 s, peak refined
  by a parabola. Gaps are left out at every lag.
- `match_peaks`: fit each reversal of the motion (0.35 s half window), take the median time
  difference over matched reversals.

Offsets outside +-0.5 s cannot be found. Both functions warn when a lag within +-10 s fits
clearly better than any inside the search, or when nothing inside correlates above 0.9 (clocks
further apart, or poor data). If it warns, align the clocks and rerun.

Use `estimate_offset`: it returns the correlation offset and warns when peak matching
disagrees by more than 20 ms. Peak matching alone can be up to 1 s off near the edge of the
search (seen from 0.40 s at a steady 0.6 Hz), without a range warning.

## Synthetic results (2026-12-29, `results/synthetic.csv`)

30 s with a 3 s still pause, 15 mm amplitude, tracker 300 Hz (0.1 mm noise, one 1 s gap),
camera 30 Hz (0.5 mm noise, 5% frames dropped), uneven timestamps, camera in a rotated frame.
Offsets of 0, +-40, 51.7, -80 and +-250 ms, 20 records each. Absolute error in ms, median / worst:

| Motion | correlation | peaks |
|---|---|---|
| frequency varying 0.3 to 1 Hz | 0.4 / 1.0 | 0.8 / 2.4 |
| steady 0.3 Hz | 0.8 / 1.8 | 2.6 / 8.4 |
| steady 0.6 Hz | 0.3 / 1.4 | 0.4 / 1.4 |
| steady 1 Hz | 0.2 / 0.6 | 0.5 / 1.4 |

The target is under 8 ms. Only the peak method on a steady 0.3 Hz motion misses it, in a few
records (worst 8.4 ms).

- The errors are the same at every offset, because the offset only moves the camera
  timestamps. So there are 20 independent records per motion, not 140.
- **Use a motion whose speed varies, or 0.3 to 0.6 Hz, when recording.** At a steady 1 Hz
  the signal repeats, flipped, every 0.5 s, which is the edge of the search. The still pause
  was enough to resolve it here.
- The peak window was widened from 0.12 to 0.35 s after checking on separate records.
- Not modelled: camera exposure, rolling shutter, a camera that measures pixels and not mm,
  tool occlusion, clock drift. P1's known offset is about -80 ms; this has not been run on it.

```bash
python3 -m pytest -q test_sync.py
OMP_NUM_THREADS=1 python3 synthetic.py
```
