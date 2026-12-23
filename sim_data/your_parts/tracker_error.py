"""Week 1 marker body errors. All poses are W_T_marker, m and xyzw."""

import numpy as np


def pivot_error(poses, offset_m):
    """N×7 W poses and fixed marker-body offset (3,) m → N×3 W shifts in m."""
    # TODO(Mariam) What changes when the marker body turns by 90 degrees?
    raise NotImplementedError("pivot_error")


def registration_error(body_points_m, touches_w_m, noise_w_m):
    """Paired K×3 body and W points plus W noise, m → clean W_T_body and W correction (4×4)."""
    # TODO(Mariam) Refit twice. Which relative pose must the stationary phantom see?
    raise NotImplementedError("registration_error")


def freeplay(t, poses, cfg, rng):
    """Elapsed s, W poses, marker axis and size in mm → N×3 equivalent B shifts in W, m."""
    # TODO(Mariam) Decide the physical model, scale and baseline sign before coding.
    raise NotImplementedError("freeplay")


def combine(poses, pivot_w_m, registration_w, freeplay_w_m):
    """W poses, two N×3 W shifts in m and one rigid W correction → N×7 W poses, m, xyzw."""
    # TODO(Mariam) Sketch the transform order. Check orientation and quaternion continuity.
    raise NotImplementedError("combine")


def perturb(t, poses, rng, cfg=None):
    """Elapsed s and N×7 W poses (m, xyzw) → perturbed poses. Optional cfg['trace'] collects draws."""
    cfg = {} if cfg is None else cfg
    trace = cfg.get("trace", {})
    pivot, reg, play = (cfg.get(k, {}) for k in ("pivot", "registration", "freeplay"))
    if not any(item.get("enabled") for item in (pivot, reg, play)):
        return poses.copy()

    # Derive stable streams even when another source is switched off.
    root = int(rng.integers(0, 2**32))

    def stream(index, source):
        return np.random.default_rng([root, index, source["seed"]])

    dp = np.zeros((len(poses), 3))
    delta = np.eye(4)
    df = np.zeros_like(dp)
    if pivot.get("enabled"):
        offset = np.asarray(pivot["offset_mm"], float) / 1000
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Supply a finite marker-body offset_mm vector")
        dp = pivot_error(poses, offset)
        trace["offset_marker_m"] = offset.tolist()
    if reg.get("enabled"):
        points, touches = reg["points"]
        count = reg["count"]
        if count not in (1, 3, 5) or count > len(touches):
            raise ValueError("Select 1, 3 or 5 distinct touches within the input set")
        if reg["sigma_mm"] is None or not np.isfinite(reg["sigma_mm"]) or reg["sigma_mm"] < 0:
            raise ValueError("Set registration.sigma_mm explicitly")
        gen = stream(1, reg)
        chosen = gen.choice(len(touches), count, replace=False)
        noise = np.zeros_like(touches, dtype=float)
        noise[chosen] = gen.normal(0, reg["sigma_mm"] / 1000, (count, 3))
        _, delta = registration_error(points, touches, noise)
        trace.update(
            indices=chosen.tolist(), noise_w_m=noise.tolist(), registration_w=delta.tolist()
        )
    if play.get("enabled"):
        axis = np.asarray(play["axis_marker"], float)
        if (
            not play["model"]
            or play["size_mm"] is None
            or not np.isfinite(play["size_mm"])
            or play["size_mm"] < 0
        ):
            raise ValueError("Choose freeplay.model and size_mm")
        if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError("Supply a verified unit axis_marker")
        df = freeplay(t, poses, play, stream(2, play))
        trace["freeplay_w_m"] = df.tolist()
    return combine(poses, dp, delta, df)
