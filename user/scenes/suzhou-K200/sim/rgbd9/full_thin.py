"""Left-arm passive turn of the 586 by 332 by 177 mm scan."""
import numpy as np

from build import TABLE
from motion import goal, smooth
from turn_box import arms


def first(m, i, x, y, a):
    """Slide the contact along the long face to keep both corners on deck."""
    A, B, _ = m.geom('carton_collision').size
    p = arms.Segment(m, 'L')
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)
    reach = A + .033
    start = x - reach*np.cos(np.radians(a)) - B*np.sin(np.radians(a))

    def target(u, gap):
        angle = a+(83.-a)*u
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        # Near the footprint diagonal, slide inwards then follow the corner
        # out again. These waypoints refer to the cup plate, never the carton.
        px = start + .003*smooth(u/.32) - .051*smooth((u-.23)/.52)
        px += (.990-start-.003+.051)*smooth((u-.77)/.23)
        py = y - .218*u - reach*s + B*c
        yaw = .1*angle - 82.4 - 5. + 5.*smooth((u-.5)/.5)
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return goal(px-(gap+.012)*nx, py-(gap+.012)*ny, yaw, hand='L',
                    height=TABLE+.185, dip=24., invert=True)

    pos, rot = target(0., .085)
    p.at(2.9, (pos+[0, 0, .155], rot))
    p.at(4., target(0., .048))
    p.arc(4.8, lambda u: target(0., .048*(1.-u)), 24)
    for f in np.linspace(.01, 1., 100):
        p.at(4.8+4.*f, target(arms.joint_roll(f, 1., .13), 0.))
    p.arc(10., lambda u: target(1., .08*u), 24)
    p.joint(12.1, ready)
    p.home(14.6)
    return p, 10.
