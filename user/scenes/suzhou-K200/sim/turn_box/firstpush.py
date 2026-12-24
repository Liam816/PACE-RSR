"""Passive left-hand turn from the measured pose after vacuum release."""

import numpy as np

from build import Z
from motion import goal
from . import arms


def firstpush(m, x, y, a, style=0., *, state=None):
    """Unpowered left-hand correction toward the interior of the deck.

    The outboard end of the cup array bears on the near end of the +Y face.
    The centre of the pad therefore sweeps beyond the carton corner. This
    offset is intentional and does not specify a vacuum acquisition point.
    The measured pose suffices for this stroke, with no predictive trials.
    """
    p = arms.Segment(m, 'L')
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)
    v = style - .5
    duration = round(3.8 + .70*v, 3)
    lever = .307 + .001*v
    travel = .218 + .4*(y-.558) - .001*(a+4.2)
    # Aim from the measured carton centre. A curved approach moves the
    # carton away from the near table edge as its projected width grows.
    def target(u, gap):
        angle = a + (54.-a)*u
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        px = x + (1.307-x)*u + .002*(u-u**2.5) - lever*c - arms.B*s
        py = y - travel*u - lever*s + arms.B*c
        yaw = .10*angle - 82.4
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return goal(px-(gap+.012)*nx, py-(gap+.012)*ny, yaw, hand='L',
                    height=Z+.024, dip=19., invert=True)

    pos, rot = target(0., .08)
    p.at(2.9, (pos+[0, 0, .11], rot))
    p.at(4., target(0., .048))
    p.arc(4.8, lambda u: target(0., .048*(1.-u)), 24)
    for f in np.linspace(.01, 1., 100):
        p.at(4.8+duration*f, target(arms.joint_roll(f, 1., .13), 0.))
    back = round(6.+duration, 3)
    p.arc(back, lambda u: target(1., .08*u), 24)
    p.joint(back+2.1, ready)
    p.home(back+4.6)
    return p, back
