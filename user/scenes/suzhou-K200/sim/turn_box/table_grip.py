"""Side pickup that leaves deck space for the subsequent left pushes."""
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from build import DT, Z
from motion import smooth
from . import arms, heavy, scene


def _compliance(lead):
    """World X feed-forward at the tool, in mm versus sweep time fraction.

    Under load the carton initially lags the commanded yaw. This pulls its
    centre inward, then pushes it back out as it catches up. Offset the wrist
    early and progressively take out this deflection as the lever rotates.
    Clamped ends keep the preload and peel stationary at the join.
    """
    time = [0., .10, .14, .18, .21, .25, .30, .34, .40, .45,
            .50, .60, .70, .76, .815, .87, .925, 1.]
    mm = np.array([0., 4.5, 11.9, 17.7, 18., 15.8, 14.45, 13.65, 12., 10.2,
                   8.2, 4.5, 1.8, 1.15, .78, .20, -.45, -.75])
    mm[1:9] += (lead-.45)*np.array([1., 4., 7., 8., 5., 1., -1., 0.])
    return CubicSpline(time, mm, bc_type='clamped')


def _stroke(m, start, s, *, correction=None):
    from .varied import at_wrist

    if correction is None:
        if s.entry == 'far':
            # A later turn changes the lag profile. Outer grips have a longer lever.
            bias = np.clip((-s.offset-.020)/.035, 0., 1.)
            mm = np.array([0,4.02,11.09,13.45,12.95,12.4,11.68,11.6,12.55,11.75,9.35,5.55,1.95,.55,0,-.7,-1.15,-1.55])
            mm[1:13] -= bias*np.array([.62,1.93,2.32,2.42,2.23,1.80,1.65,1.55,1.2,1.,.9,.3])
            correction = CubicSpline([0,.10,.14,.18,.21,.25,.30,.34,.40,.45,.50,.60,.70,.76,.815,.87,.925,1.],
                                      mm,bc_type='clamped')
        else:
            correction = _compliance(s.lead)
    rolled = scene.HOME[7:].copy()
    rolled[4] -= np.deg2rad(start.wrist_deg)
    p = arms.Segment(m, q0=rolled)
    p.knots[0] = (arms.APPROACH, rolled)
    p.joint(9.42, np.deg2rad([-24,-39,14,-92,-99,7,19]))
    if s.entry == 'far':
        p.joint(10.48, arms.PRE_JOINTS.copy())
    else:
        high = arms.grip(start.x, start.y, start.phi, .112, Z+.18, offset=s.offset, dip=s.dip)
        p.joint(10.38, p.ik.fit(arms.PRE_JOINTS, high))

    def target(x, y, a, gap, error=s.seal_error):
        point, axes = arms.grip(x,y,a,gap,Z+s.height,offset=s.offset,dip=s.dip)
        return point, Rotation.from_euler('z',error,degrees=True).as_matrix()@axes

    pull = round(12.785+s.squeeze+s.wait,3)
    for t in np.linspace(11.62,pull,175):
        u = smooth((t-11.62)/1.35)
        gap = .067-.052*u-s.preload*smooth((t-12.789)/.16)
        x = start.x-s.draw*smooth((t-12.785)/s.squeeze)
        err = s.seal_error+(s.approach_error-s.seal_error)*(1-smooth((t-11.62)/1.03))
        p.at(t, target(x,start.y,start.phi,gap,err))

    q0 = p.knots[-1][1][4]
    end = round(pull+s.duration,3)
    x0 = start.x-s.draw
    for f in np.linspace(0.,1.,221)[1:]:
        u = arms.joint_roll(f,1.,.32)
        y = u+s.turn_bias*u*(1-u)
        if s.entry == 'far':
            # Translate along the rollers before the corner can swing over the rail.
            a = s.lead*u+(1-s.lead)*smooth((u-.16)/.84)
            inward = u+.08*u*(1-u)
            x = x0+(min(s.handoff_x,x0-.003)-x0)*inward-.006*smooth((u-.43)/.50)+.001*correction(f)
        else:
            a = u+s.lead*u*(1-u)
            inward = u+.12*u*(1-u)
            x = x0+(s.handoff_x-x0)*inward-.006*smooth(u/.4)+.001*correction(f)
        pose = target(x,start.y+(s.handoff_y-start.y)*y,
                      start.phi+(s.handoff_phi-start.phi)*a,.015-s.preload)
        at_wrist(p,pull+(end-pull)*f,pose,q0-np.deg2rad(s.wrist)*u)
    # Hold briefly, then roll the lower row free before withdrawal.
    off=round(end+.16,3)
    p.arc(off,lambda u:pose,8)
    base,plate=pose
    for sec in np.arange(.02,arms.PEEL+.001,.02):
        vent=smooth(sec/.56)
        away=smooth((sec-.56)/1.25)
        theta=np.deg2rad(5*arms.joint_roll(sec,.56,.12)+26*arms.joint_roll(sec-.56,1.50,.38))
        extension=s.preload*vent+.005*smooth((sec-.32)/.22)+.0403*(np.sin(theta)-np.sin(np.deg2rad(5))*vent)
        xyz=base+plate@[-extension-.032*away,-.002*vent-.030*away,0]
        p.at(off+sec,(xyz,plate@Rotation.from_euler('z',-theta).as_matrix()))
    p.joint(off+3.75,np.deg2rad([-22,-50,-15,-93,-130,16,-13]))
    p.joint(off+5.78,np.deg2rad([-10,-43,2,-88,-102,9,-12]))
    p.joint(off+arms.RETRACT,arms.READY)
    cmd=arms.control(m,p,True)
    events=dict(turn_end_i=7360,approach_i=7900,on_i=12240,pull_i=round(pull/DT),
                handoff_i=round(end/DT),off_i=round(off/DT),peel_end_i=round((off+arms.PEEL)/DT),
                ready_i=round((off+arms.RETRACT)/DT),reorient_i=round((off+arms.RETRACT+.22)/DT),
                flip_back_end_i=len(cmd)-301,push_i=len(cmd))
    return cmd,events


def _outward(m, cmd, events):
    """Predict powered motion and vent with the actual heavy, free carton."""
    begin = events['on_i']-40
    end = events['peel_end_i']
    trial = heavy.Engine(m, cmd[begin:end])
    closest = float(trial.d.qpos[-7])
    peak = 0.
    for step in range(begin, end):
        trial.step((False, events['on_i'] <= step < events['off_i']))
        if trial.breaks or (events['pull_i']-160 <= step < events['off_i']
                            and trial.sealed[1].sum() < heavy.MIN_SEALS):
            return np.inf
        x = float(trial.d.qpos[-7])
        closest = min(closest, x)
        peak = max(peak, x-closest)
    return peak


def plan_motion(s, events=None):
    """Map sampled motion to the selected station targets for planning and logging."""
    duration = s.duration if events is None else (events['handoff_i']-events['pull_i'])*DT
    if s.entry == 'far':
        return replace(s, handoff_x=1.328, handoff_y=.576, handoff_phi=-.8, duration=duration,
                       lead=.29+.20*s.lead, turn_bias=.28+.12*s.turn_bias,
                       draw=.013+.2*(s.draw-.018), squeeze=.20)
    return replace(s, handoff_x=1.334, handoff_y=.576, handoff_phi=-.8,
                   lead=.31+.21*s.lead, turn_bias=-.145+.15*s.turn_bias,
                   duration=duration)


def pickup(m, start, s):
    """Prefer the sampled duration, with a second timing for excessive rebound.

    Prediction only chooses the right-arm command stream. The rollout starts
    from Home and independently rechecks the entire trajectory.
    """
    plan = plan_motion(s)
    best = None
    anchors = m.eq_data.copy()
    try:
        for duration in (s.duration, 4.60):
            cmd, events = _stroke(m,start,replace(plan,duration=duration))
            excursion = _outward(m,cmd,events)
            if best is None or excursion < best[0]:
                best = (excursion, cmd, events)
            if excursion < .000040:
                break
    finally:
        m.eq_data[:] = anchors
    return best[1:]
