"""Passive right-hand squaring and the unpowered relay for wide cartons."""

import numpy as np

from build import DT, TABLE
from motion import goal, smooth
from turn_box import arms
from turn_box.square import high_approach
from turn_box.varied import command
from . import labels


def stroke(m, i, x, y, a, *, z, offset, dx, finish, angle, early, trim, head,
           extra, dip=-26., retract=None, target_yaw=90., target_y=None):
    """Turn the short side with the cups, release it, then return to Home.

    The incoming pose comes from the resting free body. The desired centre
    below is the reference for the wrist path. Only the arm joints are driven.
    Lengths are in metres and yaw, dip and trim are in degrees.
    """
    A = m.geom("carton_collision").size[int(target_yaw % 180 == 0)]
    p = arms.Segment(m, "R")
    center_y = labels.center_y(i, x + dx, target_yaw+.2) if target_y is None else target_y
    pullback = max(.004, x + dx + offset - finish)
    blend = .11

    def target(u, gap=0.):
        # Smooth the transition from straight insertion to turning the corner.
        phase = (u + blend)**2 / (4. * blend) if abs(u) < blend else max(u, 0.)
        b = np.radians(a + (90. - a) * phase)
        c, s = np.cos(b), np.sin(b)
        panel = np.array([-A*c + offset*s, -A*s - offset*c])
        yaw = 90. + angle*(1. - u) + trim*u - early*smooth((-u - .04) / .17)
        normal = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
        lead = .003 * ((1. - u)**5 if u >= 0. else 1. - 5.*u)
        px = x + dx*u + .004*np.sin(np.pi*u) + lead - pullback*u**5
        center = np.array([px, y + (center_y + extra - y)*u])
        if u < 0:
            # Preserve approach clearance even on short corrective strokes.
            center[1] -= max(0.,.056-(center_y+extra-y)*head)*smooth(-u/head)
        point = center + panel + (.006 - gap)*normal
        return goal(*point, yaw, height=TABLE + z, dip=dip, invert=True)

    high_approach(p, target(-head), inward=.08, outward=.12)
    for f in np.linspace(.01, 1., 100):
        p.at(4. + f*5.8, target((1 + head)*arms.joint_roll(f, 1., .13) - head))
    back = 11.
    p.arc(back, lambda u: target(1., u*.08), 24)
    if retract is None and i in (2, 3, 6, 9):
        # With long cartons the forearm can graze the lid on the way home.
        # Resolve the retreat in Cartesian space until clear of the carton.
        point, axes = target(1., .08)
        for t in np.linspace(.05, 2.25, 45):
            shift = [-.14*smooth(t/1.9), -.17*smooth(t/1.6), .26*smooth(t/2.25)]
            p.at(back + t, (point + shift, axes))
    else:
        if retract is None:
            retract = [-17, -54, 10, -68, 91, 9, -20]
        p.joint(back + 2.26, np.radians(retract))
    p.home(back + 4.50)
    return command(m, p), dict(return_start_i=round(back/DT), return_i=round((back + 4.5)/DT))


def square(m, i, x, y, a):
    """Use the stroke calibrated for the measured height and incoming yaw."""
    if i in (1, 7):
        return stroke(m, i, x, y, a, z=.165, offset=.037, dx=-.032 if i == 1 else -.036,
                      finish=1.320, angle=-1., early=16., trim=.24 if i == 1 else .12,
                      head=.20, extra=.0002)
    if i in (2, 6):
        return stroke(m, i, x, y, a, z=.116 if i == 2 else .119, offset=.024, dx=-.013,
                      finish=1.298, angle=-3.5, early=15., trim=1.7, head=.25,
                      extra=.0011, dip=-22.)
    if i == 3:
        return stroke(m, i, x, y, a, z=.165, offset=.03, dx=-.037, finish=1.308,
                      angle=-12., early=22., trim=2.8, head=.115, extra=.001)
    if i == 4:
        return stroke(m, i, x, y, a, z=.192, offset=.035, dx=-.042, finish=1.322,
                      angle=-12., early=22., trim=2.2, head=.125, extra=.001)
    if i == 5:
        from . import full_five
        return full_five.square(m, i, x, y, a)
    if i == 8:
        return stroke(m, i, x, y, a, z=.163, offset=.039, dx=-.026, finish=1.317,
                      angle=-1., early=19., trim=.30, head=.19, extra=.0005)
    if i == 9:
        return stroke(m, i, x, y, a, z=.18, offset=.047, dx=-.016, finish=1.332,
                      angle=-3., early=21., trim=-.2, head=.165, extra=.0026)
    raise ValueError(f"No passive centering stroke for carton {i}")


def relay(m, x, y, a):
    """Move a wide carton back within the left arm's turning range."""
    A, B, _ = m.geom("carton_collision").size
    p = arms.Segment(m, "R")

    def target(u, gap):
        angle = a + (56. - a)*u
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        px = x - .103 + .005*u - .004*np.sin(np.pi*u) - A*c + B*s
        py = y + .364*u - A*s - B*c
        yaw = 80. + 8.*u
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return goal(px + (.019 - gap)*nx, py + (.019 - gap)*ny - .103*np.tan(np.deg2rad(yaw - 90)),
                    yaw, height=TABLE + .167, dip=-24., invert=True)

    high_approach(p, target(0., .059), inward=.10, outward=.11)
    for f in np.linspace(.01, 1., 100):
        u = arms.joint_roll(f, 1., .16)*1.20 - .20
        p.at(4. + 4.*f, target(max(0., u), max(0., -u)*.295))
    back = 9.2
    p.arc(back, lambda u: target(1., u*.08), 24)
    p.joint(back + 2.26, np.radians([-17, -54, 10, -68, 91, 9, -20]))
    p.home(back + 4.50)
    return p


def second_large(m, i, x, y, a):
    """Give the large cartons a second run-up with the vacuum switched off."""
    from .full import second

    # Nominal landmarks for the two open-loop strokes, measured after the
    # previous stroke settles. These are IK references, never box commands.
    mid, far = {
        2: ((1.37998, .23318, 52.940), (1.39787, .58904, 54.213)),
        6: ((1.37908, .23302, 52.464), (1.39406, .58903, 54.742)),
    }[i]
    first, _ = second(m, x, y, a, z=.194, alpha=-78., over=.095, tilt=26.,
                      dx=-.09, b=82., dy=.230, beta=-105., load=.019)
    across = relay(m, *mid)
    final, _ = second(m, *far, z=.193, alpha=-80., over=.109, tilt=25.,
                      dx=-.14, b=80., dy=.335, beta=-103., load=.021, drift=.070)
    left, right, again = (command(m, p) for p in (first, across, final))
    return np.concatenate((left, right, again)), dict(relay_i=len(left), repush_i=len(left) + len(right))
