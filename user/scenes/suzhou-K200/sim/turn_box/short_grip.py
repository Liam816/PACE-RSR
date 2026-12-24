"""Stratified infeed and pose-dependent short-panel grip for the loaded box."""
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

from motion import smooth
from . import table_grip

# World-frame station centres and yaw of the approach panel. The carton flip
# and print placement are independent of this geometric approach direction.
STATIONS = ((1.367, -.320, -77.), (1.389, -.230, -67.), (1.358, -.174, -80.),
            (1.382, -.284, -71.), (1.375, -.129, -63.))


def start_pose(seed, variant):
    x, y, phi = STATIONS[variant]
    u = np.random.default_rng([seed,106,variant,0]).uniform
    return x+u(-.003,.003), y+u(-.016,.016), phi+u(-1.5,1.5)


def _short_draw(start):
    # Keep a lateral turning reserve for steep approaches close to the edge.
    return float(np.clip((1.365-start.x)/.008, 0., 1.))


def plan_motion(start, s):
    plan = table_grip.plan_motion(s)
    near = _short_draw(start)
    # On a short draw, shift toward the centre to load more cup rows. Further
    # out, preserve the sampled offset and compensate for the longer lever.
    offset = max(plan.offset, -.060+.039*near)
    lever = np.clip((-offset-.020)/.035,0.,1.)*(1.-near)
    return replace(plan, offset=offset,
                   draw=min(plan.draw,.022-.010*near),
                   duration=min(plan.duration,5.15-.95*near),
                   handoff_x=1.334-.0004*near,
                   handoff_y=.577-.003*lever+.0008*near,
                   handoff_phi=-.59-.48*lever+.23*near)


def pickup(m, start, s):
    """Trim the early shear and the late recovery as the lever rotates."""
    p = plan_motion(start,s)
    f = np.linspace(0.,1.,221)
    correction = table_grip._compliance(p.lead)(f)
    # With a shallow initial angle the array pushes away early. With a
    # steeper one, the load lags near mid-turn and rebounds late instead.
    # At the outermost grips only the central 12 lips typically seal.
    # Limit tangential compensation there to avoid a secondary slip.
    limit = .70 if abs(p.offset) > .05 else 2.
    early = np.clip((start.phi+74.)*.20, 0., limit)
    late = np.clip((-start.phi-75.)*.25,0.,.3)+1.7*_short_draw(start)
    correction -= early*smooth(f/.16)*(1.-smooth((f-.16)/.54))
    correction += late*smooth(f/.43)*(1.-smooth((f-.43)/.53))
    return table_grip._stroke(m,start,p,correction=CubicSpline(f,correction,bc_type='clamped'))
