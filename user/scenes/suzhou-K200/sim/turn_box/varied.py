"""Seeded side pickup and two-stage, unpowered face change for a single 15 kg box."""
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from build import DT, Z, vec
from motion import goal
from constraints.turn_box import DeckGuard
from .approach_check import ApproachGuard
from .table_grip import pickup
from . import arms, heavy, parcel, scene, dynamics
from .task import Start
from .setups import Setup

FACE = '+Y'


def prepare(start, path, face=FACE, *, physics_seed=None):
    root = heavy.apply(parcel.apply(scene.calibrated_scene(), face))
    for geom in root.iter("geom"):
        if geom.get("name","").startswith("cup_"):
            geom.set("friction","1.05 .002 .0001")
    box = root.find(".//body[@name='carton']")
    box.set("pos", vec(start.pose[:3]))
    box.set("quat", vec(start.pose[3:]))
    key = root.find("keyframe/key")
    q = np.fromstring(key.get("qpos"), sep=" ")
    q[-7:] = start.pose
    key.set("qpos", vec(q))
    dynamics.apply(root, physics_seed)
    return scene.compile_scene(root, path)


@dataclass(frozen=True)
class Motion:
    entry: str
    offset: float
    height: float
    dip: float
    approach_error: float
    seal_error: float
    preload: float
    draw: float
    squeeze: float
    wait: float
    duration: float
    lead: float
    turn_bias: float
    handoff_x: float
    handoff_y: float
    handoff_phi: float
    wrist: float
    first: float
    second: float
    square: float


def sample(seed, pose_seed=None, entry="mixed"):
    xyz = np.random.default_rng(seed if pose_seed is None else pose_seed)
    if entry=="mixed":
        # Preserve the infeed when a pose seed is specified. Choice of how
        # early to turn on the near station depends on the *motion* seed.
        cell_rng=np.random.default_rng(np.random.SeedSequence([seed if pose_seed is None else pose_seed,42]))
        style_rng=np.random.default_rng(np.random.SeedSequence([seed,30]))
        entry="far" if cell_rng.random()>.80 else ("near" if style_rng.random()<.15 else "matched")
    if entry not in ("near","far","matched"):
        raise ValueError(entry)
    early=entry!="far"
    if early:
        x,y,a=xyz.uniform([1.352,-.300,-81.],[1.372,-.226,-72.])
    else:
        x,y,a=xyz.uniform([1.344,-.447,-78.],[1.353,-.406,-74.])
    r = np.random.default_rng(np.random.SeedSequence([seed, 15]))
    u = r.uniform
    start = Start(x, y, a, 0, u(168.1,171.9))
    offset = u(*[(-.024,-.014),(-.039,-.033),(-.060,-.054)][r.integers(3)])
    return start, Motion(entry,offset,u(.004,.007),u(12,14),u(-5,5),u(-.50,.22),
                         u(.013,.0155),u(.017,.022),u(.23,.27),u(.56,1.23) if early else u(.65,1.37),
                         u(4.0,5.15) if early else u(4.5,5.7),
                         u(-.20,.34) if entry=="matched" else (u(.22,.95) if early else u(.22,.60)),
                         u(-.095,.21) if entry=="matched" else (u(-.20,.22) if early else u(.17,.51)),
                         u(1.276,1.29),u(.55,.58),u(-1.,6.5),u(10.,29.),
                         u(),u(),u())


def at_wrist(p,t,target,angle):
    # Command the redundant swivel without moving the contact point. The
    # seventh row constrains the actual J5, not the plate's world heading.
    ik = p.ik
    q = p.knots[-1][1].copy()
    point, frame = target
    for _ in range(15):
        x, R = ik.pose(q,True)
        err = np.r_[point-x, Rotation.from_matrix(frame@R.T).as_rotvec(), angle-q[4]]
        if np.linalg.norm(err)<3.e-7:
            return p.joint(t,q)
        J = np.vstack([ik.J[:,ik.ids], [0.,0.,0.,0.,1.,0.,0.]])
        step = np.linalg.solve(J,err)
        q += step/max(1.,abs(step).max()/.12)
        if np.any(q<=ik.lim[:,0]+.01) or np.any(q>=ik.lim[:,1]-.01):
            break
    raise ValueError(('swivel',t,np.degrees(q).round(1)))


def secondpush(m,x,y,a,style):
    """Unpowered left sweep of the vertical corner exposed by firstpush."""
    p=arms.Segment(m,'L')
    pre=np.radians([20,-43,-12,-84,-89,7,29])
    p.joint(1.64,pre)
    # Limit the initial reach while keeping the corner against the outer
    # cups. Rotate the plate faster for an early handoff from the first push.
    delta = np.clip(a-48.8,-1.,1.)
    offset = x-1.270-.0047*delta
    duration = round(3.75+.45*style,3)

    def target(u,gap):
        b=np.deg2rad(a+(75.-a)*u)
        c,s=np.cos(b),np.sin(b)
        corner=np.array([c*arms.A-s*arms.B,s*arms.A+c*arms.B])
        yaw=-93.+(-12.+3.*delta)*u
        normal=np.array([np.cos(np.deg2rad(yaw)),np.sin(np.deg2rad(yaw))])
        center=np.array([x-offset-.069*u+.013*np.sin(np.pi*u),
                         y+(.197-.002*delta-y)*u])
        xy=center+corner+(.012-gap)*normal
        return goal(*xy,yaw,hand='L',height=Z+.070,dip=26,invert=True)

    pos,R=target(0,.095)
    p.at(2.9,(pos+[-.065,0,.15],R))
    p.at(3.96,target(0,.045))
    for f in np.linspace(.005,1.,200):
        u=arms.joint_roll(f,1.,.20)*1.19-.19
        p.at(4.+f*duration,target(max(0.,u),max(0.,-u)*.235))
    back=round(5.2+duration,3)
    p.arc(back,lambda u:target(1,u*.08),24)
    p.joint(back+2.1,pre)
    p.home(back+4.6)
    return p,back


def pose(d):
    q=d.qpos[-7:]
    a=Rotation.from_quat(np.roll(q[3:],-1)).as_euler('ZYX',degrees=True)[0]
    return (float(q[0]),float(q[1]),float(a))


def command(m,p):
    times=arms.times(p.knots[-1][0]+.45)
    desired=np.tile(scene.HOME,(len(times),1))
    side = slice(0,7) if p.ik.side == "L" else slice(7,14)
    desired[:,side]=p.curve(times)
    return arms.feed(m,desired)


class Policy:
    """One continuous simulation. Plan each stroke from the measured rest pose."""
    def __init__(self,m,start,s,setup=Setup()):
        from .vision import Detector
        self.m=m
        self.s=s
        self.setup=setup
        self.guard=DeckGuard(m)
        self.approach=None
        self.detect=Detector(m,[parcel.label(setup.label)])
        self.transitions=[]
        if setup.variant >= 0 and not setup.roller:
            if setup.long_grip:
                from . import long_grip as planner
            else:
                from . import short_grip as planner
            self.cmd,self.events=planner.pickup(m,start,s)
            self.plan=planner.plan_motion(start,s)
        else:
            self.cmd,self.events=pickup(m,start,s)
            from .table_grip import plan_motion
            self.plan=plan_motion(s,self.events)
        self.engine=heavy.Engine(m,self.cmd)
        self.failure=None

    def run_to(self,end):
        e=self.engine
        ev=self.events
        if e.i in (ev.get('relay_i'),ev.get('square_i')):
            self.approach=ApproachGuard(self.m,e.i)
            self.approach.check(e.d.qpos,e.i)
        while e.i<end:
            e.step((False,ev['on_i']<=e.i<ev['off_i']))
            self.guard.check(e.d.qpos,e.i)
            if self.approach is not None:
                self.approach.check(e.d.qpos,e.i)
                if e.i>=self.approach.end:
                    self.approach=None
            if ev['pull_i']-160<=e.i<ev['off_i'] and e.sealed[1].sum()<heavy.MIN_SEALS:
                raise ValueError('insufficient sealed rims before or during transport')
        self.transitions.append(dict(step=e.i,pose=pose(e.d)))

    def append(self,fn,style):
        x,y,a = self.servo.observe() if self.servo else pose(self.engine.d)
        # Keep local panel signs in the model and in the optical detector.
        # Only IK uses the equivalent half-turn of the rectangular footprint.
        if self.setup.flip:
            a=(a-180.+90.)%360.-90.
        p,back=fn(self.m,x,y,a,style)
        if hasattr(p,"candidates"):
            self.transitions[-1]["planning"]=p.candidates
        start=self.engine.i
        if self.servo:
            ev=self.events
            stage=next(k for k in ('square_i','recorner_i','repush_i','relay_i','corner_i','push_i')
                       if ev.get(k)==start)
            ref=command(self.m,p)
            if stage=='square_i':
                yaw={'+X':180.,'-X':0.,'+Y':90.,'-Y':-90.}[self.setup.label]
                target=(.482 if self.setup.label=='-Y' else .477,yaw)
                ev.update(self.servo.drive(ref,stage,1,goal=target,back=round(back/DT)))
                self.servo.recover(target,self.engine.half[int(yaw%180==0)])
            else:
                self.servo.drive(ref,stage,int(stage=='relay_i'))
            self.cmd=self.engine.cmd
            return ev.get('return_start_i'),ev.get('return_i')
        self.cmd=np.vstack([self.cmd,command(self.m,p)])
        self.engine.cmd=self.cmd
        return start+round(back/DT),start+round(p.knots[-1][0]/DT)

    def finish(self):
        from .feedback import Servo
        from .firstpush import firstpush
        from .square import square
        from .vision import FRAME_STEPS
        e=self.engine
        ev=self.events
        try:
            self.servo = (Servo(e,ev,lambda engine,_: self.guard.check(engine.d.qpos,engine.i))
                          if e.packing is not None else None)
            self.guard.check(e.d.qpos,0)
            self.run_to(len(self.cmd))
            if self.setup.label[1]=='X':
                from . import short_finish as closing
                square=closing.square
            if not self.setup.long_grip:
                self.append(firstpush,self.s.first)
                self.run_to(len(self.cmd))
                ev['corner_i']=e.i
                self.append(secondpush,self.s.second)
                self.run_to(len(self.cmd))
            if self.setup.opposite:
                from .relay import relay
                ev['relay_i']=e.i
                self.append(relay,self.s.square)
                self.run_to(len(self.cmd))
                ev['repush_i']=e.i
            if self.setup.label[1]=='X':
                self.append(closing.firstpush,self.s.first)
                self.run_to(len(self.cmd))
                ev['recorner_i' if self.setup.opposite else 'corner_i']=e.i
                if self.servo:
                    # Choose the smallest reachable inboard contact shift
                    # before committing a single joint command.
                    x,y,a = self.servo.observe()
                    if self.setup.flip:
                        a=(a-180.+90.)%360.-90.
                    for reach in (0.,.012,.024,.036):
                        try:
                            closing.secondpush(self.m,x,y,a,self.s.second,reach=reach)
                            break
                        except ValueError:
                            if reach == .036:
                                raise
                    self.append(partial(closing.secondpush,reach=reach),self.s.second)
                else:
                    self.append(closing.secondpush,self.s.second)
                self.run_to(len(self.cmd))
            ev['square_i']=e.i
            # The chamfered shell projects asymmetrically after a half turn.
            # Shift the contact sweep by 5 mm on the reverse long face.
            center_y=.482 if self.setup.label=='-Y' else .477
            if self.setup.label=='-Y':
                square=partial(square,center_y=center_y)
            if self.servo:
                self.append(square,self.s.square)
                for tick, q in self.servo.confirmation:
                    seen = self.detect.update(tick,q)
                pixel = parcel.bounds(self.detect.view,self.setup.label).mean(0)[0]
                if not seen or abs(pixel-319.5)>=2. or abs(q[-6]-center_y)>=.002:
                    raise ValueError('target not seen and centred before return')
                valves=np.zeros((len(self.cmd),2),bool)
                valves[ev['on_i']:ev['off_i'],1]=True
                return self.cmd,valves
            ev['return_start_i'],ev['return_i']=self.append(partial(square,state=e.d),self.s.square)
            ev['center_i']=ev['return_start_i']-1200
            # Confirm the single target while squaring the carton. Only an
            # aligned and centred box may finish the task and go to Home.
            self.run_to(ev['center_i']-500)
            while e.i < ev['return_start_i']:
                for _ in range(FRAME_STEPS):
                    e.step((False,False))
                    self.guard.check(e.d.qpos,e.i)
                # The centre of the projected silhouette depends on both the
                # pose and which dimension of this box faces the camera.
                if self.detect.update(e.i,e.d.qpos) and abs(e.d.qpos[-6]-center_y)<.002:
                    pixel=parcel.bounds(self.detect.view,self.setup.label).mean(0)[0]
                    if abs(pixel-319.5)<2.:
                        ev['lock_i']=e.i
                        break
            if 'lock_i' not in ev:
                raise ValueError("target not seen and centred before return")
            self.run_to(len(self.cmd)-1)
        except ValueError as exc:
            self.failure=str(exc)
            if self.servo and e.i>=len(self.cmd):
                self.cmd=e.cmd[:e.i].copy()
            # The archive contains the state before each command. Keep the
            # last integrated state too if a failure occurs between strokes.
            if e.i==len(self.cmd):
                self.cmd=np.vstack([self.cmd,self.cmd[-1]])
            else:
                self.cmd=self.cmd[:e.i+1]
        valves=np.zeros((len(self.cmd),2),bool)
        valves[ev['on_i']:ev['off_i'],1]=True
        return self.cmd,valves
