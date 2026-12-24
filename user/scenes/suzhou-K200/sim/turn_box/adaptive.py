"""Plan one side grip from the reset pose before the first actuator command."""
from dataclasses import dataclass
from functools import partial

import numpy as np

from build import AJ
from motion import IK
from . import arms


@dataclass(frozen=True)
class Plan:
    offset_mm: float
    dip_deg: float
    height_mm: float
    expected_seals: int
    reach_margin_mm: float
    lead_mm: float
    compression_s: float
    pregrasp_margin_mm: float
    touch_margin_mm: float
    valid_cups: list
    candidates: int
    ik_attempts: int

    def target(self):
        return partial(arms.grip,offset=self.offset_mm*.001,dip=self.dip_deg)


class Reach:
    """Upper bound for the loaded model, with wrist offset in the pad frame."""
    def __init__(self,model):
        ik=IK(model,'R')
        pad,axes=ik.pose(arms.PRE_JOINTS)
        joints=[ik.d.joint(f'Joint{i}_R') for i in range(1,8)]
        p=np.array([j.xanchor for j in joints])
        S,E,W=p[0],p[3],p[6]
        norm=np.linalg.norm
        # Include the small non-coincidence of nominally intersecting axes.
        eps=(2*norm(np.cross(p[2]-S,joints[2].xaxis))+norm(S-p[1])
             +norm(p[4]-p[5])+norm(p[5]-W))
        self.limit=norm(S-E)+norm(E-W)+eps
        self.shoulder=S
        self.offset=axes.T@(W-pad)

    def measure(self,point,rotation):
        wrist=point+rotation@self.offset
        distance=np.linalg.norm(wrist-self.shoulder)
        return dict(shoulder_m=self.shoulder,required_wrist_m=wrist,bound_mm=1000*self.limit,
                    distance_mm=1000*distance,margin_mm=float(1000*(self.limit-distance)))


def coverage(model,offset,dip):
    # Check each rim, not just its centre. Normal and contact face share yaw.
    stems=np.array([model.body(f'stem_R_{i:02d}').pos for i in range(14)])
    radii=np.array([model.geom(f'cup_R_{i:02d}').size[0] for i in range(14)])
    p,R=arms.grip(0.,0.,0.,offset=offset*.001,dip=dip)
    xyz=(stems-model.site('pad_R').pos)@R.T+p
    margin=np.minimum(arms.B-abs(xyz[:,1]),arms.H-abs(xyz[:,2]-arms.Z))-radii
    return np.flatnonzero(margin>.0005).tolist()


def compensation(start,seals):
    # Project the normal stroke along +X. With fewer sealed rims, more of
    # the early pull goes into yaw. Allocate additional inward travel before
    # the sweep, with a modest velocity increase for an outward-facing push.
    forward=max(0.,float(np.cos(np.deg2rad(start.phi))))
    projected=18.*forward
    load=max(0.,10./seals-1.)
    lead=min(17.,projected+35.*load)
    duration=.32-.02*min(1.,forward/.17)-.01*min(1.,load*7/3)
    return lead,duration


def candidates(model,start):
    reach=Reach(model)
    def margins(o,dip):
        return [reach.measure(*arms.grip(start.x,start.y,start.phi,gap,offset=o*.001,
                                        dip=dip))['margin_mm'] for gap in (.067,.015)]
    baseline=min(margins(-106,17))
    # Near extension, trade a small amount of deck clearance for wrist reach.
    preferred=17.+float(np.clip((12.-baseline)/12.,0.,1.))
    options=[]
    for o in range(-106,-159,-4):
        for dip in (17.,18.,19.):
            pre,touch=margins(o,dip)
            margin=min(pre,touch)
            if margin<=0:
                continue
            cups=coverage(model,o,dip)
            if len(cups)<7 or not all(any(a<=k<b for k in cups) for a,b in ((0,5),(5,9),(9,14))):
                continue
            # Prefer >=4 mm reserve, full rows, then a short shift from
            # the nominal grasp. IK below is decisive even with positive reach.
            rank=(max(0.,4.-margin),-len(cups),abs(dip-preferred),abs(o+106))
            options.append((rank,o,dip,pre,touch,cups))
    for i,(_,o,dip,pre,touch,cups) in enumerate(sorted(options),1):
        lead,duration=compensation(start,len(cups))
        yield Plan(o,dip,19.,len(cups),min(pre,touch),lead,duration,
                   pre,touch,cups,len(options),i)


def plan_grip(model,start):
    """Try kinematic paths only. No contact rollout or result selection here."""
    lo,hi=model.jnt_range[AJ].T
    last_error=None
    for plan in candidates(model,start):
        target=plan.target()
        try:
            path=arms.pull(model,start,target,draw=.015+.001*plan.lead_mm,
                           compression_s=plan.compression_s)
            commands=arms.control(model,arms.search(path,1.04,target))
        except ValueError as exc:
            if not exc.args or not isinstance(exc.args[0],tuple):
                raise
            last_error=exc
            continue
        if np.all((lo<=commands)&(commands<=hi)):
            return plan,target,path,commands
    raise ValueError(('R','no side grip met reach, rim and IK requirements')) from last_error
