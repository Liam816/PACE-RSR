"""Unpowered presentation of carton 07's -Y panel."""
import numpy as np

from build import TABLE
from motion import goal, smooth
from turn_box import arms
from turn_box.square import high_approach
from turn_box.varied import command
from . import full_square


def _sweep(m, x, y, a):
    """Sweep the near corner clockwise using the right arm with the valve off."""
    p = arms.Segment(m, 'R')
    A, B, _ = m.geom('carton_collision').size

    def target(u, gap):
        angle = np.radians(-a + (64. + a)*u)
        c, s = np.cos(angle), np.sin(angle)
        yaw = 82. - 5.*u
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        px = x - .035*u + .009*np.sin(np.pi*u) - (A+.068)*c - B*s
        py = y + .120*u + (A+.068)*s - B*c
        return goal(px - (gap+.012)*nx, py - (gap+.012)*ny, yaw,
                    height=TABLE+.164, dip=-26., invert=True)

    high_approach(p, target(0., .062), inward=.08, outward=.135)
    p.arc(4.8, lambda u: target(0., .062*(1-u)), 24)
    for f in np.linspace(.01, 1., 100):
        p.at(4.8 + 4*f, target(arms.joint_roll(f, 1., .13), 0.))
    p.arc(10., lambda u: target(1., .08*u), 24)
    point, axes = target(1., .08)
    # A direct joint-space retreat would sweep the plate back into the box.
    for t in np.linspace(.05, 2.5, 50):
        shift = [.006*smooth(t/1.7), -.21*smooth(t/2.3), .14*smooth(t/2.5)]
        p.at(10.+t, (point + shift, axes))
    p.home(15.3)
    return command(m, p)


def _corner(m, x, y, a):
    """Continue around the corner on the left until the label is in view."""
    A, B, _ = m.geom('carton_collision').size
    p = arms.Segment(m, 'L')
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)

    def target(u, gap):
        angle = np.radians(a + (-76. - a)*u)
        c, s = np.cos(angle), np.sin(angle)
        yaw = -84. + 6.*u
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        px = x - .020*u - .130 - A*c - B*s
        py = y - .090*u - A*s + B*c - .130*np.tan(np.deg2rad(90 + yaw))
        return goal(px + (.012-gap)*nx, py + (.012-gap)*ny, yaw,
                    hand='L', height=TABLE+.245, dip=26., invert=True)

    point, axes = target(0., .095)
    p.at(2.9, (point + [-.065, 0., .150], axes))
    p.at(3.96, target(0., .045))
    for f in np.linspace(.005, 1., 200):
        u = arms.joint_roll(f, 1., .20)*1.19 - .19
        p.at(4. + 4.*f, target(max(0., u), max(0., -u)*.235))
    p.arc(9.2, lambda u: target(1., .08*u), 24)
    p.joint(11.3, ready)
    p.home(13.8)
    return command(m, p)


def clockwise(m, i, pose, stage):
    """Present the lower panel by reversing direction after the suction pull."""
    from .turns import align

    if stage == 'push_i':
        return align(m, *pose, start_x=1.22, cx=1.24, angle=-91., trim=-97.,
                     end=.195, z=.20)
    if stage == 'relay_i':
        return _sweep(m, *pose)
    if stage == 'repush_i':
        return _corner(m, *pose)
    raise ValueError(stage)


def square_clockwise(m, i, pose):
    x, y, a = pose
    return full_square.stroke(
        m, i, x, y, a % 180., z=.18, offset=-.180, dx=-.014, finish=1.327,
        angle=4., early=24., trim=1.2, head=.36, extra=-.001, dip=-25.,
        target_yaw=-90.)
