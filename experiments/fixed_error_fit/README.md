# Fixed-error fit (nine parameters)

The "fixed-error fit" comparison method: one rigid registration correction (6) and one burr
offset correction (3), constant over the fit window, fitted to a stereo cloud. Untouched-bone
points are matched to the pre-drill surface and cut-surface points to the swept burr, as in the
proposal (12_23, "Swept burr and evidence-labeled residuals"). Huber loss, Levenberg-Marquardt,
zero-mean prior (1 mm, 1 degree).

```bash
python -m pytest -q        # derivatives, noise-free recovery, flat-plate observability
python synthetic.py        # about 1 minute, writes results/synthetic.txt
```

`fit.fit(cloud, is_cut, drill, phantom, c)` takes a cloud in the tracker frame, a cut/untouched
label per point, the marker poses with the nominal burr offset, and any phantom object with
`value` and `grad` (signed distance in the CT frame). The returned `dp, dt, Rd` are corrections;
the error the twin carries is the opposite sign.

**Per-direction confidence.** `result.std` is the std of each parameter; `result.unmeasured()`
lists directions the data alone pin down worse than 0.5 mm or degree. With a flat phantom top
it reports the two in-plane shifts and the rotation about the normal as unmeasured.

## Synthetic results (2026-12-28, 20 trials per row)

Injected: burr 1.0 mm, registration 0.5 mm and 0.5 degree, cloud noise 0.1 mm. Burr-centre
error left, 90th percentile, mm:

| Cut depth | composite (no labels) | labeled | proposal draft: composite / labeled |
|---|---|---|---|
| 0.5 | 0.12 | 0.02 | 0.44 / 0.15 |
| 1.5 | 0.02 | 0.02 | 0.03 / 0.03 |
| 3.0 | 0.02 | 0.02 | 0.04 / 0.04 |

The early test's pattern holds: labels only matter for shallow cuts. The numbers differ because
the original setup (geometry, path, error sizes) is not recorded, so this is a new test, not an
exact reproduction.

| Stress case (labeled, 3 mm) | burr p90 (mm) | registration p90 (mm) |
|---|---|---|
| noise 0.3 mm | 0.07 | 0.35 |
| cloud bias 0.5 mm (camera or depth) | 0.51 | 0.54 |
| cloud bias 1.0 mm | 1.03 | 1.04 |
| drifting freeplay 0.5 mm | 0.47 | 0.11 |
| drifting freeplay 1.0 mm | 0.97 | 0.11 |
| flat phantom top | 0.02 | 0.51 (3 directions unmeasured) |

## Limits

- Data come from the fit's own shape model, with perfect cut/untouched labels and independent
  noise. This checks the estimator only. It is not the simulator, stereo, or a real cut.
- **The reported confidence covers random noise only.** A rigid cloud bias passes almost one to
  one into both estimates while the reported std stays near 0.01 mm. The 0.5 mm camera
  alignment target still applies.
- A static fit cannot follow drifting freeplay. That is the case the tracker-plus-vision method
  is meant to handle.
- Real stereo noise is correlated, so the std will be optimistic there.
- Next (week of Jan 4): run on the simulated stereo cavity. Needs a voxel signed distance for
  the CT phantom and cut/untouched labels from the pre-drill images.
