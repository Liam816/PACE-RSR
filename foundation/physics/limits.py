"""In-place hard stops for scalar joints and groups of orthogonal slides.

Position and velocity addresses can differ, e.g. after a free joint.
"""

import numpy as np


def project_interval(data, positions, velocities, lower, upper):
    """Clamp positions and remove only velocity pointing out of bounds."""
    q = data.qpos[positions]
    v = data.qvel[velocities]
    outward = ((q < lower) & (v < 0)) | ((q > upper) & (v > 0))
    data.qvel[velocities] = np.where(outward, 0, v)
    data.qpos[positions] = np.clip(q, lower, upper)


def project_radius(data, positions, velocities, radius):
    """Limit each last-axis group to a ball, preserving tangential motion."""
    positions, velocities = np.asarray(positions), np.asarray(velocities)
    q = data.qpos[positions]
    squared = (q * q).sum(axis=-1)
    outside = squared > radius**2
    if outside.any():
        normal = q[outside] / np.sqrt(squared[outside, None])
        ids = velocities[outside]
        data.qpos[positions[outside]] = radius * normal
        radial = (data.qvel[ids] * normal).sum(axis=-1, keepdims=True)
        data.qvel[ids] -= normal * np.maximum(0, radial)
