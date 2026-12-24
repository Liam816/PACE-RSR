"""Additional K200 pickup and waybill combinations for the scanned cartons."""

from rgbd9 import full


def choices(i: int) -> list[tuple[full.Pick, str]]:
    """Return alternative starting plans, excluding the standard infeed sample."""
    if not 1 <= i <= 9:
        return []
    # Scans 2 and 6 use this same infeed pose in the default sampler.
    options = [] if i in (2, 6) else [(full.base_pick(i, 2468), "+Y")]
    if i in (1, 2, 4, 6, 7, 9):
        options.append((full.sample(i, 2468), "-X"))
    return options
