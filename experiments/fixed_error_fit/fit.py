"""Nine-parameter static fit: burr offset (3) and rigid phantom registration (6).

The "fixed-error fit" comparison method. It assumes one constant pivot error and one constant
registration error over the fit window, and finds both from a stereo cloud:

  untouched-bone points should lie on the pre-drill surface       (tells registration)
  cut-surface points should lie on the swept burr's boundary      (tells the burr offset)

Units are mm. W is the tracker frame, B the phantom (CT) frame, D the drill marker body.
A correction moves the nominal registration T0 = (R0, t0), W <- B, about a fixed centre c:

  T x_B = c + Rd (T0 x_B - c) + dt          burr centre  p_k = Rk (p0 + dp) + o_k

The returned dp, dt, Rd are corrections. The error the twin carries (tracker minus actual,
ALIGNMENT.md) is the opposite of dp.

`phantom` is anything with value(y) (signed distance, negative inside bone) and grad(y) in B.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

NAMES = ["burr x", "burr y", "burr z", "reg tx", "reg ty", "reg tz", "reg rx", "reg ry", "reg rz"]
# One unit of each parameter: 1 mm, 1 mm, 1 degree. Also the default prior sigma.
SCALE = np.array([1.0] * 6 + [np.pi / 180] * 3)

BURR_RADIUS = 1.8            # mm. The 3.6 mm burr itself, for real cuts
# mm. SAINT removes voxels as if the burr were this large (experiments/removal_model: best
# radius on the actual burr path, 0.35 mm voxels). Use it for cuts made in the simulator.
SIMULATED_CUT_RADIUS = 2.1


@dataclass
class Drill:
    R: np.ndarray            # K x 3 x 3, marker orientation in W
    o: np.ndarray            # K x 3, marker origin in W
    p0: np.ndarray           # nominal burr centre in D
    radius: float = BURR_RADIUS  # SIMULATED_CUT_RADIUS for clouds of simulated cuts
    valid: np.ndarray = None  # K-1 bools: segment k..k+1 was drilling without a dropout

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(len(self.o) - 1, bool)

    def centres(self, dp):
        return self.R @ (self.p0 + dp) + self.o


def swept_distance(x, drill, dp, chunk=500):
    """Signed distance of points to the swept burr (negative inside), and its derivative in dp."""
    p = drill.centres(dp)
    keep = np.flatnonzero(drill.valid)
    a, ab = p[keep], p[keep + 1] - p[keep]
    ab2 = np.maximum((ab**2).sum(1), 1e-12)
    d = np.empty(len(x))
    grad = np.empty((len(x), 3))
    for start in range(0, len(x), chunk):
        xs = x[start:start + chunk]
        rel = xs[:, None] - a[None]
        alpha = np.clip((rel * ab).sum(2) / ab2, 0, 1)
        gap = rel - alpha[..., None] * ab
        dist = np.linalg.norm(gap, axis=2)
        j = dist.argmin(1)
        i = np.arange(len(xs))
        al, k = alpha[i, j][:, None, None], keep[j]
        n = gap[i, j] / np.maximum(dist[i, j], 1e-12)[:, None]
        d[start:start + chunk] = dist[i, j] - drill.radius
        lever = (1 - al) * drill.R[k] + al * drill.R[k + 1]
        grad[start:start + chunk] = -np.einsum("mi,mij->mj", n, lever)
    return d, grad


def residuals(theta, cloud, is_cut, drill, phantom, T0, c, sigma, mode):
    """Residuals / sigma and their Jacobian in the scaled parameters.

    mode "labeled": cut points use the sweep, the rest use the pre-drill surface.
    mode "composite": every point uses max(pre-drill, -sweep), labels ignored.
    """
    dp, dt, Rd = theta
    R0, t0 = T0
    v = cloud - c - dt
    y = (v @ Rd + c - t0) @ R0                  # B-frame point, T^-1 x
    f = phantom.value(y)
    g = phantom.grad(y) @ (Rd @ R0).T           # gradient in W
    Jf = np.zeros((len(cloud), 9))
    Jf[:, 3:6] = -g
    # d f / d omega for Rd <- exp(omega) Rd  is  g^T [v]x
    Jf[:, 6:9] = np.cross(g, v)

    if mode == "labeled":
        r, J = f.copy(), Jf.copy()
        d, gd = swept_distance(cloud[is_cut], drill, dp)
        r[is_cut] = d
        J[is_cut] = 0
        J[np.flatnonzero(is_cut), :3] = gd
    elif mode == "composite":
        d, gd = swept_distance(cloud, drill, dp)
        cut_side = -d > f
        r = np.where(cut_side, -d, f)
        J = Jf.copy()
        J[cut_side] = 0
        J[cut_side, :3] = -gd[cut_side]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    sigma = np.broadcast_to(sigma, len(cloud))
    return r / sigma, J * SCALE / sigma[:, None]


def _huber(r, k=1.345):
    a = np.abs(r)
    return np.where(a <= k, 0.5 * r**2, k * (a - 0.5 * k)).sum(), np.minimum(1.0, k / np.maximum(a, 1e-12))


def _prior(theta, prior_sigma):
    dp, dt, Rd = theta
    return np.concatenate([dp, dt, Rotation.from_matrix(Rd).as_rotvec()]) / SCALE / prior_sigma


def _step(theta, u):
    dp, dt, Rd = theta
    delta = u * SCALE
    return dp + delta[:3], dt + delta[3:6], Rotation.from_rotvec(delta[6:]).as_matrix() @ Rd


def fit(cloud, is_cut, drill, phantom, c, T0=(np.eye(3), np.zeros(3)), sigma=0.1,
        mode="labeled", prior_sigma=1.0, iters=60):
    """Levenberg-Marquardt with a Huber loss and a zero-mean prior.

    cloud: M x 3 stereo points in W. is_cut: M bools (ignored by "composite").
    Ambiguous, rim, tool and debris points must be left out by the caller.
    """
    args = (cloud, is_cut, drill, phantom, T0, c, sigma, mode)
    theta = (np.zeros(3), np.zeros(3), np.eye(3))
    r, J = residuals(theta, *args)
    cost, w = _huber(r)
    lam = 1e-3
    for _ in range(iters):
        a = _prior(theta, prior_sigma)
        Ja = np.eye(9) / prior_sigma
        H = (J * w[:, None]).T @ J + Ja.T @ Ja
        u = -np.linalg.solve(H + lam * np.diag(np.diag(H)), J.T @ (w * r) + Ja.T @ a)
        trial = _step(theta, u)
        rt, Jt = residuals(trial, *args)
        ct, wt = _huber(rt)
        if ct + 0.5 * np.sum(_prior(trial, prior_sigma) ** 2) < cost + 0.5 * a @ a:
            theta, r, J, cost, w = trial, rt, Jt, ct, wt
            lam = max(lam / 3, 1e-6)
            if np.linalg.norm(u) < 1e-4:
                break
        else:
            lam *= 5
            if lam > 1e6:
                break
    return Result(theta, J * np.sqrt(w)[:, None], prior_sigma, r)


class Result:
    def __init__(self, theta, A, prior_sigma, r):
        self.dp, self.dt, self.Rd = theta
        self.rms = float(np.sqrt(np.mean(r**2)))
        # Confidence comes from the data only, so the prior cannot make a direction look measured.
        _, s, Vt = np.linalg.svd(A, full_matrices=False)
        self.directions = Vt                                   # rows, scaled units
        self.direction_std = 1.0 / np.maximum(s, 1e-12)        # in units of 1 mm / 1 degree
        # Std of each parameter with the prior included; equals the prior where data say nothing.
        cov = np.linalg.inv(A.T @ A + np.eye(9) / prior_sigma**2)
        self.std = np.sqrt(np.diag(cov))

    @property
    def rotation_deg(self):
        return np.degrees(Rotation.from_matrix(self.Rd).as_rotvec())

    def unmeasured(self, limit=0.5):
        """Directions whose data-only std exceeds `limit` mm or degrees."""
        return self.directions[self.direction_std > limit]

    def report(self):
        values = np.concatenate([self.dp, self.dt, self.rotation_deg])
        lines = [f"  {n:7s} {v:+7.3f} +- {s:.3f} {'deg' if 'r' in n[-2:] else 'mm'}"
                 for n, v, s in zip(NAMES, values, self.std)]
        for vec, std in zip(self.directions, self.direction_std):
            if std > 0.5:
                top = np.argsort(-np.abs(vec))[:3]
                mix = ", ".join(f"{vec[i]:+.2f} {NAMES[i]}" for i in top if abs(vec[i]) > 0.2)
                how = f"data std {std:.3g}" if std < 100 else "no information"
                lines.append(f"  unmeasured ({how}): {mix}")
        return "\n".join(lines)
