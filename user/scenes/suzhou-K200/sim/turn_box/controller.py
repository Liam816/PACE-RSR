"""Policy observes the simulated carton. Arm targets and valve states are its only outputs."""
import numpy as np
from functools import partial
from build import DT
from physics import Engine
from .vision import Detector, FRAME_STEPS
from . import arms
from .adaptive import plan_grip

class Policy:
    def __init__(self,m,start,*,adaptive=True,initial_ctrl=None):
        self.m=m
        self.detector=Detector(m)
        self.plan=None
        if adaptive:
            self.plan,self.target,self.p,self.cmd=plan_grip(m,start)
        else:
            self.target=partial(arms.grip,offset=-.106)
            self.p=arms.pull(m,start,self.target)
            self.cmd=arms.control(m,arms.search(self.p,1.04,self.target))
        if initial_ctrl is not None:
            np.testing.assert_allclose(initial_ctrl,arms.HOME,atol=1e-9,rtol=0)
            self.cmd[0]=initial_ctrl
        self.e=Engine(m,self.cmd)
        self.checkpoints={}

    def move(self,end,inspect=False):
        while self.e.i<end:
            i=self.e.i
            self.e.step((False,round(arms.VAC_START/DT)<=i<getattr(self,'off',np.inf)))
            if inspect and self.e.i%FRAME_STEPS==0:
                if self.detector.update(self.e.i,self.e.d.qpos):
                    return True
        return False

    def rotate(self):
        if not self.move(len(self.cmd)-1,inspect=True):
            raise RuntimeError(("No label confirmed",self.detector.trace[-3:]))
        self.lock=self.e.i
        self.checkpoints[self.lock]=self.e.d.qpos.copy()
        if self.lock < round(arms.INSPECT/DT):
            raise RuntimeError(("Unexpected early alignment in transport",self.lock))
        self.off=self.lock+round((arms.BRAKE+arms.HOLD)/DT)
        self.p.knots=[(t,q) for t,q in self.p.knots if t<=self.lock*DT+1e-8]
        tail=arms.control(self.m,arms.stop(self.p,self.target),returning=True)
        self.cmd=np.concatenate([self.cmd[:self.lock],tail[self.lock:]])
        self.e.cmd=self.cmd
        self.push=len(self.cmd)-1
        self.move(self.push)
        self.checkpoints[self.push]=self.e.d.qpos.copy()
        q=self.e.d.qpos[-7:]
        w,x,y,z=q[3:]
        self.rest=np.array([*q[:2],(np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))+90)%180-90])
        return self.rest

    def finish(self):
        cmd=np.vstack([self.cmd[:self.push],arms.center(self.m,*self.rest)])
        valves=np.zeros((len(cmd),2),bool)
        valves[round(arms.VAC_START/DT):self.off,1]=True
        return cmd,valves

    def events(self):
        return dict(lock_i=self.lock,off_i=self.off,push_i=self.push,
                    peel_end_i=self.off+round(arms.PEEL/DT),
                    flip_back_end_i=self.push-300,
                    turn_end_i=round(arms.TURN_END/DT),approach_i=round(arms.APPROACH/DT),
                    pull_i=round(arms.PULL/DT),ready_i=self.off+round(arms.RETRACT/DT),
                    reorient_i=self.off+round((arms.RETRACT+.22)/DT),
                    center_i=self.push+round(arms.CENTER/DT),
                    return_start_i=self.push+round(arms.BACK/DT),
                    return_i=self.push+round(arms.RETURN/DT))
