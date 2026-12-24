"""Near-square and clockwise entries for the wider K200 scans."""

from dataclasses import replace
from math import radians, sin

from build import SEAM
from rgbd9 import assets, full


def entry(i, x, distance, tilt, **grasp):
    """Anchor the local -X midpoint at the signed seam distance in metres."""
    phi = tilt - 90.0
    y = SEAM + distance + assets.half(i)[0] * sin(radians(phi))
    return replace(full.sample(i), x=x, y=float(y), phi=phi, delay=0.0, **grasp)


def choices(i: int) -> list[tuple[full.Pick, str]]:
    """Offer additional starting poses for a right-side unpowered square."""
    if i == 2:
        return [
            (entry(2, 1.320, -0.160, 0.0), "-X"),
            (entry(2, 1.319, 0.130, -5.0, offset=-0.076, z=0.119), "-X"),
        ]
    if i == 6:
        # Lateral clearance at the longest diagonal is only a few mm.
        return [
            (entry(6, 1.323, 0.080, -5.0, mid=1.3891), "-X"),
            (entry(6, 1.320, -0.160, 0.0, mid=1.38925), "-X"),
        ]
    if i == 9:
        return [
            (entry(9, 1.309, 0.210, 1.0), "-X"),
            (entry(9, 1.290, 0.100, -6.0, offset=-0.062), "-X"),
        ]
    return []
