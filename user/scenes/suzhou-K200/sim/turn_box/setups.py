"""Balanced groups of face assignments, with independently sampled poses."""
from dataclasses import dataclass, replace

import numpy as np
from . import parcel


@dataclass(frozen=True)
class Setup:
    grip: str = '-X'
    label: str = '+Y'
    flip: int = 0
    variant: int = -1
    roller: bool = False

    @property
    def long_grip(self):
        return self.grip[1]=='Y'

    @property
    def opposite(self):
        return self.grip[1]==self.label[1]

    @property
    def route(self):
        return 'opposite' if self.opposite else ('long' if self.long_grip else 'short')

    @property
    def grip_heading_offset(self):
        return 180*self.flip-(90 if self.long_grip else 0)


def assignment(index, invert=False):
    """One cycle samples every panel, both sizes and both label distances."""
    long_side = index%2 == 1
    variant = index//2
    flip = int((index in (2,3,4,5,8)) != invert)
    if long_side:
        grip, label = '+Y', '+X'
    else:
        grip, label = '-X', ('+X' if variant in (1,3) else '+Y')
    if flip:
        grip, label = (('+' if f[0]=='-' else '-')+f[1] for f in (grip,label))
    return Setup(grip,label,flip,variant)


def _with_infeed(items):
    # Only complete packs have a coverage constraint. Retain the four
    # long-face entries and assign two short-face entries to the far line.
    if len(items) != 9:
        return items
    return [replace(cfg, roller=True) if not cfg.long_grip and cfg.variant in (0, 2)
            else cfg for cfg in items]


def mixed_layout(first, count, setup_seed=None):
    # Adjacent and opposite faces are separate strata. Each nine-pack has
    # four long and five short pickups. The seed sets both order and poses.
    order = (np.arange(count)+first-1)%9
    invert = bool((first-1)//9 % 2)
    if setup_seed is None:
        return _with_infeed([assignment(int(i),invert) for i in order])
    # Randomize the order and the panel signs independently from arm styles.
    # Shuffle positions *within* each geometry so every nine-pack covers
    # all four physical panels, including both opposite-label routes.
    rng=np.random.default_rng(setup_seed)
    short=iter(rng.permutation(5))
    long=iter(rng.permutation(4))
    invert=bool(rng.integers(2))
    items=[]
    for i in rng.permutation(9)[:count]:
        panel=assignment(int(i),invert)
        variant=next(long if panel.long_grip else short)
        items.append(replace(panel,variant=int(variant)))
    return _with_infeed(items)


def draw(seed, setup):
    from .varied import sample
    if setup.roller:
        if setup.long_grip:
            raise ValueError('Far entry requires a short-side grip')
        start,s=sample(seed,None,'far')
        # A longer inward stroke helps counter the loaded carton's mid-turn
        # rebound. Shift the far approach 8 mm in X without resampling.
        x = start.x + .008
        return replace(start,x=x,flip=setup.flip),s
    if setup.long_grip:
        from .long_grip import start_pose
    else:
        from .short_grip import start_pose
    start,s=sample(seed,None,'near')
    x,y,a=start_pose(seed,setup.variant)
    return replace(start,x=x,y=y,phi=a,flip=setup.flip),s


def check_layout(cases):
    if len(cases)!=9:
        return
    poses=np.array([[start.x,start.y,start.phi+180*cfg.flip] for cfg,start in cases])
    grips={cfg.grip for cfg,_ in cases}
    labels={cfg.label for cfg,_ in cases}
    routes={cfg.route for cfg,_ in cases}
    if (grips != set(parcel.FACES) or labels != set(parcel.FACES)
        or len(routes)!=3 or any(c.grip==c.label for c,_ in cases)
        or sum(c.long_grip for c,_ in cases)!=4 or sum(c.opposite for c,_ in cases)!=2
        or len({(c.grip,c.label) for c,_ in cases})<6):
        raise ValueError("Missing grip/label coverage")
    if (len(np.unique(poses[:,:2].round(3),axis=0))!=9 or np.ptp(poses[:,0])<.020
        or np.ptp(poses[:,1])<.110 or np.ptp(poses[:,2]%180.)<65.):
        raise ValueError("Insufficient initial pose diversity")
    # Old saved batches have no roller assignment. Preserve their replay.
    if any(c.roller for c, _ in cases):
        from build import HALF, SEAM
        angles = np.radians(poses[:,2])
        far_edge = poses[:,1] + HALF[0]*abs(np.sin(angles)) + HALF[1]*abs(np.cos(angles))
        if sum(c.roller and y <= SEAM for (c,_),y in zip(cases,far_edge,strict=True)) < 2:
            raise ValueError('Expected at least two cartons entirely on rollers')
