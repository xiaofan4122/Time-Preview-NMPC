from __future__ import annotations

import numpy as np


def wrap_angle(angle):
    """Wrap an angle or angle array to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle_scalar(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def interp_angle(query, xp, angles):
    """Interpolate wrapped angles by unwrapping first."""
    return wrap_angle(np.interp(query, xp, np.unwrap(angles)))


def clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(float(value), float(lower)), float(upper)))

