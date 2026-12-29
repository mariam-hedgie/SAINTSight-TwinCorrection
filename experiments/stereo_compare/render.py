"""Rectified stereo pairs of a channel of known depth, with exact ground truth.

The scene is a textured stone plate about 460 mm from the camera with one straight channel.
Camera values are Juan's C2 rectified pair (sim_data/config/rig.yaml). Units mm, left
camera frame: x right, y down, z away.
"""
import numpy as np

W, H = 1920, 1080
F = 9494.203794
CX_L, CX_R, CY = 857.738342, 1349.889008, 617.200813
BASE = 26.5083
DOFFS = CX_R - CX_L                      # Z = F * BASE / (d + DOFFS)

Z0, TILT_X, TILT_Y = 460.0, 0.05, 0.03   # plate depth at the axis and its slope
WIDTH, WALL = 7.0, 0.75                  # channel opening, horizontal run of each wall


def profile(x, y, along):
    """0 on the plate, 1 on the channel floor, between on the walls. along = "x" or "y"."""
    across = y - (CY_MM if along == "x" else 0) if along == "x" else x - CX_MM
    return np.clip((WIDTH / 2 - np.abs(across)) / WALL, 0, 1)


# Put the channel in the middle of the left image.
CX_MM = (W / 2 - CX_L) * Z0 / F
CY_MM = (H / 2 - CY) * Z0 / F


def surface(x, y, depth, along):
    return Z0 + TILT_X * x + TILT_Y * y + depth * profile(x, y, along)


def _lattice(i, j, k, seed):
    h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _noise(p, cell, seed):
    q = p / cell
    i = np.floor(q).astype(np.int64)
    t = q - i
    t = t * t * (3 - 2 * t)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1])
                     * (t[..., 2] if dz else 1 - t[..., 2]))
                out = out + w * _lattice(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def texture(p, seed=0):
    """Solid noise in [-1, 1], so the walls are textured like the plate."""
    octaves = ((0.12, 0.25), (0.3, 0.3), (0.8, 0.25), (2.5, 0.2))
    return sum(a * (2 * _noise(p, c, seed + n) - 1) for n, (c, a) in enumerate(octaves)) * 2


def _hit(origin, cx, depth, along, step=0.02):
    """Depth of the first surface hit for every pixel of a camera at `origin`, looking along +z."""
    origin_x, origin_y, origin_z = origin
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rx, ry = (u - cx) / F, (v - CY) / F
    # Hit on the tilted plate: oz + z = Z0 + TILT_X (ox + rx z) + TILT_Y (oy + ry z)
    z = (Z0 + TILT_X * origin_x + TILT_Y * origin_y - origin_z) / (1 - TILT_X * rx - TILT_Y * ry)
    inside = profile(origin_x + rx * z, origin_y + ry * z, along) > 0
    x_r, y_r, zz = rx[inside], ry[inside], z[inside]
    live = np.arange(zz.size)
    while live.size:
        t = zz[live] + step
        gap = surface(origin_x + x_r[live] * t, origin_y + y_r[live] * t, depth, along) - origin_z - t
        zz[live] = np.where(gap > 0, t, t + gap)      # interpolate the crossing
        live = live[gap > 0]
    z[inside] = zz
    return z, rx, ry


def _shade(x, y, depth, along, e=0.02):
    gx = (surface(x + e, y, depth, along) - surface(x - e, y, depth, along)) / (2 * e)
    gy = (surface(x, y + e, depth, along) - surface(x, y - e, depth, along)) / (2 * e)
    normal = np.stack([gx, gy, -np.ones_like(gx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    light = np.array([0.3, -0.3, -0.9])
    return 0.35 + 0.65 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)


def _image(origin, cx, depth, along, contrast, seed):
    z, rx, ry = _hit(origin, cx, depth, along)
    x, y, z = origin[0] + rx * z, origin[1] + ry * z, origin[2] + z      # world points
    value = np.zeros((H, W))
    for rows in np.array_split(np.arange(H), 8):
        p = np.stack([x[rows], y[rows], z[rows]], -1)
        value[rows] = (165 + 80 * contrast * texture(p, seed)) * _shade(x[rows], y[rows], depth, along)
    return value, z, x, y


def pair(depth, along, contrast=1.0, noise=2.0, seed=0, camera=(0.0, 0.0, 0.0), noise_seed=None):
    """Left and right RGB uint8 images, and left-view ground truth.

    `camera` moves the rig (no rotation). `seed` fixes the stone texture, `noise_seed` the
    sensor noise. Ground-truth x, y, z are world points; z is the depth when the camera is at 0.
    """
    rng = np.random.default_rng(seed if noise_seed is None else noise_seed)
    cam = np.asarray(camera, float)
    left, z, x, y = _image(cam, CX_L, depth, along, contrast, seed)
    right = _image(cam + [BASE, 0, 0], CX_R, depth, along, contrast, seed)[0]

    def finish(img):
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        return np.repeat(img[..., None], 3, axis=2)

    return finish(left), finish(right), dict(z=z, x=x, y=y, profile=profile(x, y, along))
