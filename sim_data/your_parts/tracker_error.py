"""YOUR PART: tracker error model for run B (the open-loop, tracker-only twin).

perturb(t, poses, rng) -> poses
  t:     (N,) seconds since start, 10 ms apart
  poses: (N, 7) TRUE drill marker poses x, y, z, qx, qy, qz, qw (world frame, metres)
  rng:   numpy Generator (seeded per run, so runs are repeatable)
  returns (N, 7) poses as the tracker-driven twin would receive them.

Things to decide (and cite in the paper):
  - which error sources: slow drift, per-frame jitter, latency, a constant
    calibration offset (pivot / registration error), line-of-sight dropouts
  - magnitudes (Atracsys spec vs what Juan's pilot data shows)
  - whether error lives on the marker pose or propagates through the marker->tip lever arm
"""
import numpy as np


def perturb(t: np.ndarray, poses: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # YOUR PART
    raise NotImplementedError("Design the tracker error model in your_parts/tracker_error.py")
