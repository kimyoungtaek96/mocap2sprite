"""Rotation matrices for (frames,) arrays of angles in radians."""
import numpy as np


def axis_rotation(axis, angles):
    angles = np.atleast_1d(np.asarray(angles, float))
    c, s = np.cos(angles), np.sin(angles)
    out = np.zeros((len(angles), 3, 3))
    i = "XYZ".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    out[:, i, i] = 1
    out[:, j, j] = c
    out[:, k, k] = c
    out[:, j, k] = -s
    out[:, k, j] = s
    return out


def compose(angles, axes):
    """Multiply rotations left to right. angles is (frames, len(axes))."""
    angles = np.asarray(angles, float)
    out = np.repeat(np.eye(3)[None], len(angles), axis=0)
    for column, axis in enumerate(axes):
        out = out @ axis_rotation(axis, angles[:, column])
    return out
