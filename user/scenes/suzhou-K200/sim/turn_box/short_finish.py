"""Passive quarter turn after long-panel pickup, short panel towards camera.

Angles use the carton frame in which +X carries the label. A 180-degree
flip of the carton and label gives an identical plan. All paths control
arm joints only and leave the 15 kg load to the contact solver.
"""
import numpy as np

from build import Z
from motion import goal, smooth
from . import arms
from .square import high_approach


def _left(m):
    path = arms.Segment(m, 'L')
    ready = np.deg2rad([20,-43,-12,-84,-89,7,29])
    path.joint(1.64, ready)
    return path, ready


def _release(p, back, target, ready):
    p.arc(back, lambda u: target(1.,u*.08), 24)
    p.joint(back+2.1, ready)
    p.home(back+4.6)
    return p, back


def _normal(angle):
    yaw = np.radians(angle)
    return np.array([np.cos(yaw), np.sin(yaw)])


def firstpush(m, x, y, a, style=.5, *, state=None):
    """Push the short face with the near end of the left array.

    This stroke allows a bounded push back into the table. The other arm
    remains parked.
    """
    p, ready = _left(m)
    duration = round(3.8+.7*(style-.5), 3)
    b = a % 180.-90.
    lever = .241
    travel = .260+.3*(y-.554)

    def target(u, gap):
        angle = b+(55.8-b)*u
        c, s = _normal(angle)
        px = x+((x-.005)-x)*u+.002*(u-u**2.5)-lever*c-arms.A*s
        py = y-travel*u-lever*s+arms.A*c
        yaw = .1*angle-82.4
        nx, ny = _normal(yaw)
        return goal(px-(gap+.012)*nx, py-(gap+.012)*ny, yaw, hand='L',
                    height=Z+.024, dip=19., invert=True)

    pos, rot = target(0., .08)
    p.at(2.9, (pos+[0,0,.13],rot))
    p.at(4., target(0.,.048))
    p.arc(4.8, lambda u: target(0.,.048*(1.-u)),24)
    for f in np.linspace(.01,1.,100):
        p.at(4.8+f*duration,target(arms.joint_roll(f,1.,.13),0.))
    return _release(p, round(6.+duration,3), target, ready)


def secondpush(m, x, y, a, style=.5, *, reach=0.):
    """Slide towards the exposed vertical corner before right-arm takeover."""
    p, ready = _left(m)
    duration = round(3.75+.45*style,3)
    b = a % 180.-90.
    dx = .037+1.5*(1.378-x)

    def target(u, gap):
        c, s = _normal(b+(87.-b)*u)
        corner = np.array([c*arms.B-s*arms.A,s*arms.B+c*arms.A])
        yaw = -91.-13.*u
        center = np.array([x-.078+dx*u+.012*np.sin(np.pi*u),y+(.165-y)*u])
        # Leave reach for the raised corner of the longer, eccentric loads.
        center[0] -= reach*(1-smooth(u/.62))
        xy = center+corner+(.012-gap)*_normal(yaw)
        return goal(*xy,yaw,hand='L',height=Z+.070,dip=26,invert=True)

    pos, rot = target(0.,.095)
    p.at(2.9,(pos+[-.065,0,.15],rot))
    p.at(3.96,target(0.,.045))
    for f in np.linspace(.005,1.,200):
        u = arms.joint_roll(f,1.,.20)*1.19-.19
        p.at(4.+f*duration,target(max(0.,u),max(0.,-u)*.235))
    return _release(p, round(5.2+duration,3), target, ready)


def square(m, x, y, a, style=.5, *, state=None):
    """Approach from outside the carton and align its short panel."""
    p = arms.Segment(m, 'R')
    length = round(4.80+.4*style,3)
    b = a % 180.-180.

    def target(u, gap=0.):
        # Smoothly introduce rotation as the first passive rims load.
        blend = .11
        phase = (u+blend)**2/(4.*blend) if abs(u)<blend else max(u,0.)
        c, s = _normal(b-b*phase)
        panel = np.array([.029*c+arms.B*s,.029*s-arms.B*c])
        yaw = 90.-11.5*(1.-u)+.58*u-12.*smooth((-u-.04)/.17)
        lead = .0055*((1.-u)**5 if u>=0. else 1.-5.*u)
        px = x+(1.292-x)*u+.003*np.sin(np.pi*u)+lead-.010*u**8
        center = np.array([px,y+(.479-y)*u])
        point = center+panel+(.006-gap)*_normal(yaw)
        return goal(*point,yaw,height=Z+.056,dip=-26,invert=True)

    high_approach(p, target(-.21), inward=.10, outward=.10)
    for f in np.linspace(.01,1.,100):
        p.at(4.+f*(length+.8),target(1.21*arms.joint_roll(f,1.,.13)-.21))
    back = round(6.+length,3)
    p.arc(back,lambda u: target(1.,u*.08),24)
    p.joint(back+2.26,np.radians([-17,-54,10,-68,91,9,-20]))
    p.home(back+4.50)
    return p, back
