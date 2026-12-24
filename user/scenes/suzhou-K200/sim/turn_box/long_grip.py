"""Right-hand long panel pickup. The infeed can expose either physical long face."""
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from build import DT, Z
from motion import smooth
from . import arms, scene


def start_pose(seed,variant):
    """A stratified sample across the right-hand entry for a long-side pickup."""
    r=np.random.default_rng(np.random.SeedSequence([seed,47]))
    point=np.array([(1.371,-.276,12.),(1.364,-.213,16.),(1.380,-.244,19.5),(1.369,-.181,21.3)][variant])
    return tuple(point+r.uniform([-.003,-.010,-1.5],[.003,.010,1.5]))


def _grip(x, y, phi, gap, z, *, offset, dip):
    # The local +Y panel has inward normal at phi-90 degrees. Rotating the
    # carton by 180 degrees with Start.flip exposes -Y at that world pose.
    return arms.grip(x,y,phi-90.,gap+arms.B-arms.A,z,offset=offset,dip=dip)


def plan_motion(start, s):
    """Limit first-contact draw to preserve room for the rotating long edge."""
    return replace(s, offset=s.offset-.040, squeeze=s.squeeze+.025,
                   draw=min(s.draw,max(.010,start.x-1.347)),
                   lead=.31+.21*s.lead, turn_bias=-.145+.15*s.turn_bias,
                   handoff_x=1.323, handoff_y=.572, handoff_phi=82.5)


def pickup(m, start, s):
    """Transport from Home through passive venting using a single valve pulse."""
    from .varied import at_wrist
    s = plan_motion(start,s)
    # A shorter lever arm than on the short panel reduces the X deflection
    # during initial yaw. Keep the same final peel displacement in millimetres.
    times = [0.,.10,.14,.18,.21,.25,.30,.34,.40,.45,.50,.60,.70,.76,.815,.87,.925,1.]
    mm = np.array([0.,4.5,11.9,17.7,18.,15.8,14.45,13.65,12.,10.2,8.2,
                   4.5,1.8,1.15,.78,.2,-.45,-.75])
    mm[:14] *= .47
    correction = CubicSpline(times, mm, bc_type='clamped')
    rolled = scene.HOME[7:].copy()
    rolled[4] -= np.deg2rad(start.wrist_deg)
    p = arms.Segment(m, q0=rolled)
    p.knots[0] = (arms.APPROACH, rolled)
    p.joint(9.42, np.deg2rad([-24,-39,14,-92,-99,7,19]))
    high = _grip(start.x, start.y, start.phi, .112, Z+.18, offset=s.offset, dip=s.dip)
    p.joint(10.38, p.ik.fit(arms.PRE_JOINTS, high))

    def target(x, y, a, gap, error=s.seal_error):
        point, axes = _grip(x,y,a,gap,Z+s.height,offset=s.offset,dip=s.dip)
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
