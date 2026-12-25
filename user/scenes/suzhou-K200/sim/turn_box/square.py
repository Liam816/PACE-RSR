"""Final unpowered right-hand push for the 15 kg parcel."""
import numpy as np

from build import Z
from motion import goal, smooth
from scipy.spatial.transform import Rotation, Slerp
from constraints.turn_box import DeckGuard
from . import arms, parcel


def high_approach(p, target, *, inward=.075, outward=.10):
    """Reach the right side of a carton in 4 s, approaching at contact height.

    Start at Home. Move out at full height, then descend outside the box.
    Resolve the tool pose at 50 ms intervals so joint interpolation cannot
    swing the cup array over the lid on its way to the pre-contact pose.
    """
    start, initial_axes = p.ik.pose(p.q0)
    point, axes = target
    orient = Slerp([0., 1.], Rotation.from_matrix([initial_axes, axes]))
    offset = np.array([inward, outward])
    outside = point[:2] - offset
    for t in np.linspace(.05, 4., 80):
        out = smooth(t/1.6)
        down = smooth((t-1.)/2.)
        enter = smooth((t-2.9)/1.1)
        tip = np.empty(3)
        tip[:2] = start[:2] + (outside-start[:2])*out + offset*enter
        tip[2] = start[2] + (point[2]-start[2])*down
        p.at(t, (tip, orient(smooth(t/2.)).as_matrix()))


def square(m, x, y, a, style=0., *, state=None, face, alignment):
    """Passive centring after an early handoff, with the box still on the deck.

    The far end of the right cup array first bears on a vertical corner.
    As the carton turns, more cups bear against the short face. Optional
    state is the measured MuJoCo state before the first arm command.
    """
    from copy import copy
    import physics

    center_y, heading = parcel.target(face)
    guard = DeckGuard(m)
    attempts = []
    best = None
    options = (1,0,2) if a-70.-55.*(y-.18)<-1.6 else (0,1,2)
    for option in options:
        try:
            p, back = _table_stroke(m, x, y, a, style, option, center_y)
        except ValueError:
            if option == 2 and best is None:
                raise
            continue
        if state is None:
            return p, back
        t = arms.times(back)
        q = np.tile(arms.HOME,(len(t),1))
        q[:,7:] = p.curve(t)
        trial = physics.Engine(m,arms.feed(m,q),vacuum=False)
        trial.d = copy(state)
        closest, excursion = x,0.
        rejected = False
        for _ in range(len(t)-1):
            trial.step((False,False))
            try:
                guard.check(trial.d.qpos,trial.i)
            except ValueError as exc:
                rejected = True
                attempts.append(dict(option=option, rejected=str(exc), selected=False))
                break
            px = trial.d.qpos[-7]
            closest = min(px,closest)
            excursion = max(excursion,px-closest)
        if rejected:
            continue
        dy, da = parcel.alignment_error(trial.d.qpos, face)
        row = dict(option=option, outward_mm=float(1000*excursion), yaw_deg=heading+da,
                   y_error_mm=1000*dy, tested_steps=trial.i, selected=False)
        attempts.append(row)
        score = max(excursion/.00005, abs(da)/alignment.yaw_tolerance_deg,
                    abs(dy)/alignment.center_tolerance_m)
        # Retain the outward-travel limit even when no candidate meets all
        # goals. The episode validator evaluates the resulting motion.
        rank = (excursion > .00005, score)
        if best is None or rank < best[0]:
            best = rank, p, back, row
        if excursion <= .00005 and alignment.accepts(dy,da):
            break
    if best is None:
        raise ValueError("no right-hand path with sufficient deck reserve")
    _, p, back, row = best
    row['selected'] = True
    p.candidates = attempts
    return p, back


def _table_stroke(m, x, y, a, style, option, center_y=.477):
    p = arms.Segment(m, 'R')
    # A longer available stroke permits an earlier handoff. Reduce the
    # inwards draw when more of the stroke is needed to rotate the parcel.
    reserve = a - 70. - 55.*(y-.18)
    dx = np.clip(-.020-.002*reserve,-.029,-.016)
    trim = np.clip(.12-.39*min(reserve,0.)-.15*max(reserve,0.),-.20,1.6)
    far = np.clip((x-1.302)/.008,0.,1.)
    trim += .18*far
    # Adjust lateral reach to stay clear of the elbow extension limit.
    offset = .039-.001*far
    early = np.clip((x-1.297+.004*(a-70.)-.47*(y-.16))*440,0.,9.)
    blend = .10+.022*np.clip((1.300-x)/.010,0.,1.)
    load, angle = .003, -2.
    if option == 1:
        offset, load, angle, blend = .038,.0025,1.,.10
        trim += .18*(1.-far)
    elif option == 2:
        offset, load, angle, blend = .036,.0035,1.,.10
        trim += .18*(1.-far)
    finish = .004+max(0.,x+dx+offset-(1.325 if reserve<-1.6 else 1.327))
    power = 5 if x>1.306 and reserve < -1.6 else 8
    length = round(4.80+.40*style, 3)

    def target(u, gap=0.):
        # Blend rotation into the approach over a finite interval. A sudden
        # change in tangential velocity can kick the carton outwards.
        phase = (u+blend)**2/(4.*blend) if abs(u)<blend else max(u,0.)
        b = np.radians(a + (90.-a)*phase)
        c,s = np.cos(b),np.sin(b)
        panel = np.array([-arms.A*c+offset*s, -arms.A*s-offset*c])
        yaw = 90.+angle*(1.-u)+trim*u-early*smooth((-u-.04)/.17)
        normal = np.array([np.cos(np.radians(yaw)),np.sin(np.radians(yaw))])
        lead = load*((1.-u)**5 if u>=0. else 1.-5.*u)
        px = x+dx*u+.004*np.sin(np.pi*u)+lead-finish*u**power
        center = np.array([px,y+(center_y+.001-y)*u])
        point = center + panel + (.006-gap)*normal
        return goal(*point,yaw,height=Z+.056,dip=-26,invert=True)

    high_approach(p, target(-.21))
    for f in np.linspace(.01,1.,100):
        p.at(4.+f*(length+.8),target(1.21*arms.joint_roll(f,1.,.13)-.21))
    back = round(6.+length,3)
    p.arc(back,lambda u: target(1.,u*.08),24)
    p.joint(back+2.26,np.radians([-17,-54,10,-68,91,9,-20]))
    p.home(back+4.50)
    return p,back
