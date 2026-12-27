"""Image-only, rectified stereo check for the black sphere drawn by the SAINT plugin."""

import cv2
import numpy as np


def _candidates(image, radius_range):
    """Fully visible dark circles, with no tracker or previous-frame prior."""
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mask = cv2.inRange(gray, 0, 45)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    for contour in contours:
        (u, v), r = cv2.minEnclosingCircle(contour)
        if not radius_range[0] <= r <= radius_range[1]:
            continue
        if min(u, v, width - 1 - u, height - 1 - v) <= r:
            continue
        if cv2.contourArea(contour) >= 0.90 * np.pi * r**2:
            yield u, v, r


def detect_pair(left, right, rig, diameter_mm):
    """Return [[uL, vL], [uR, vR]] in pixels, or None unless exactly one pair fits."""
    shape = (rig["image"]["height"], rig["image"]["width"])
    if any(image.shape[:2] != shape for image in (left, right)):
        raise ValueError("Image resolution does not match the stereo rig")
    intrinsics = rig["intrinsics"]
    offset = intrinsics["cx_right_px"] - intrinsics["cx_left_px"]
    baseline = rig["stereo"]["baseline_m"]
    radius_m = diameter_mm / 2000
    # Approximate pinhole radius over a deliberately broad 0.35–0.60 m working range.
    radii = intrinsics["fy_px"] * radius_m / np.array([0.60, 0.35])
    matches = []
    right_candidates = list(_candidates(right, radii))
    for u, v, r in _candidates(left, radii):
        for x, y, s in right_candidates:
            if abs(y - v) > 2 or abs(s - r) > 2:
                continue
            # Eliminate f/Z between the sphere radius and corrected disparity.
            predicted_radius = radius_m * (u - x + offset) / baseline
            if abs((r + s) / 2 - predicted_radius) <= 3:
                matches.append([[u, v], [x, y]])
    return np.asarray(matches[0]) if len(matches) == 1 else None
