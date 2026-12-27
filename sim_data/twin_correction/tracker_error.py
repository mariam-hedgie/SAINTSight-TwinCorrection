"""Week 1 marker body errors. All poses are W_T_marker, m and xyzw."""

import numpy as np
from saintsim.poses_csv import validate
from scipy.spatial.transform import Rotation


def pivot_error(poses, offset_m):
    """N×7 W poses and fixed marker-body offset (3,) m → N×3 W shifts in m."""
    # The pivot bias is a vector, so only the marker's rotation acts on it.
    marker_to_world = Rotation.from_quat(poses[:, 3:])
    return marker_to_world.apply(offset_m)


def _fit_body_to_world(body, world):
    """Least-squares rigid fit of paired points in metres (Kabsch)."""
    body_center = body.mean(axis=0)
    world_center = world.mean(axis=0)
    covariance = (body - body_center).T @ (world - world_center)
    u, singular, vt = np.linalg.svd(covariance)
    # A plane constrains rotation, but a line leaves rotation about it unknown.
    if singular[1] <= np.finfo(float).eps * 3 * singular[0]:
        raise ValueError("Registration requires non-collinear landmarks")
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        # Reject a mirror reflection along the least constrained direction.
        vt[-1] *= -1
        rotation = vt.T @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = world_center - rotation @ body_center
    return transform


def registration_error(body_points_m, touches_w_m, noise_w_m):
    """Paired K×3 body and W points plus W noise, m → clean W_T_body and W correction (4×4)."""
    body, touches, noise = (np.asarray(a, float) for a in (body_points_m, touches_w_m, noise_w_m))
    if (
        body.ndim != 2
        or body.shape[1] != 3
        or len(body) < 3
        or touches.shape != body.shape
        or noise.shape != body.shape
        or not np.isfinite([body, touches, noise]).all()
    ):
        raise ValueError("Expected at least three matched finite K×3 rows in metres")
    clean = _fit_body_to_world(body, touches)
    noisy = _fit_body_to_world(body, touches + noise)
    # Express the drill in the noisy phantom frame, then put that frame at
    # the clean pose. AMBF keeps the phantom fixed throughout the replay.
    return clean, clean @ np.linalg.inv(noisy)


def _lateral_drift(t, axis, interval_s, rng):
    """Smooth, bounded unit-scale drift in the plane normal to the marker-frame shaft."""
    if interval_s is None or not np.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("Set a positive drift interval_s")
    # Start from the coordinate axis least parallel to the shaft.
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    phase = (t - t[0]) / interval_s
    segment = np.floor(phase).astype(int)
    angle = rng.uniform(0, 2 * np.pi, segment[-1] + 2)
    anchors = np.cos(angle[:, None]) * u + np.sin(angle[:, None]) * v
    # Zero slope at each join. Interpolate by elapsed seconds, not row number.
    fraction = (phase - segment)[:, None]
    weight = fraction**2 * (3 - 2 * fraction)
    return (1 - weight) * anchors[segment] + weight * anchors[segment + 1]


def freeplay(t, poses, cfg, rng):
    """Return N×3 tracker-minus-actual tip errors in W metres.

    size_mm is maximum one-sided displacement. Both candidate models are
    transverse to axis_marker. A physical burr deflection has the opposite sign.
    """
    t = np.asarray(t, float)
    poses = np.asarray(poses, float)
    if t.ndim != 1:
        raise ValueError("Expected one time per pose")
    validate(t, poses)
    axis = np.asarray(cfg.get("axis_marker"), float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("Supply a verified unit axis_marker")
    axis = axis / np.linalg.norm(axis)
    size_mm = cfg.get("size_mm")
    if size_mm is None or not np.isfinite(size_mm) or size_mm < 0:
        raise ValueError("Set a nonnegative freeplay size_mm")
    size_m = size_mm / 1000
    rotation = Rotation.from_quat(poses[:, 3:])

    if cfg.get("model") == "drift":
        deflection = _lateral_drift(t, axis, cfg.get("interval_s"), rng)
        return -size_m * rotation.apply(deflection)

    if cfg.get("model") == "motion":
        pivot = np.asarray(cfg.get("pivot_marker_m"), float)
        if pivot.shape != (3,) or not np.isfinite(pivot).all():
            raise ValueError("Motion freeplay needs the dataset's nominal pivot_marker_m")
        # Use tip motion including the lever arm. A pure marker rotation can move the tip.
        tip = poses[:, :3] + rotation.apply(pivot)
        step = np.diff(tip, axis=0, prepend=tip[:1])
        shaft = rotation.apply(axis)
        # Backlash: the estimated tip leads the physical burr. Project the
        # accumulated lag onto the current transverse plane as the shaft turns.
        # A stop holds the lag. A small reversal only takes up part of the slack.
        lag = np.zeros_like(step)
        for i in range(1, len(t)):
            candidate = lag[i - 1] + step[i]
            candidate -= shaft[i] * (candidate @ shaft[i])
            length = np.linalg.norm(candidate)
            lag[i] = candidate * (size_m / length) if length > size_m else candidate
        return lag

    raise ValueError("Choose freeplay.model 'drift' or 'motion'")


def combine(poses, pivot_w_m, registration_w, freeplay_w_m):
    """W poses, two N×3 W shifts in m and one rigid W correction → N×7 W poses, m, xyzw."""
    correction = Rotation.from_matrix(registration_w[:3, :3])
    shifted = poses[:, :3] + pivot_w_m + freeplay_w_m
    position = correction.apply(shifted) + registration_w[:3, 3]
    orientation = correction * Rotation.from_quat(poses[:, 3:])
    quat = orientation.as_quat()
    # q and -q represent the same rotation. Carry each sign change forward.
    dots = np.sum(quat[1:] * quat[:-1], axis=1)
    quat[1:] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
    return np.column_stack((position, quat))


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
        df = freeplay(t, poses, play, stream(2, play))
        trace["freeplay_w_m"] = df.tolist()
    return combine(poses, dp, delta, df)
