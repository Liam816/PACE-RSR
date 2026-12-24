"""Segmented wrist, acquisition and single-arm side centring controller."""
import numpy as np
from scipy.interpolate import CubicSpline
from build import Z, HALF, DT
from motion import IK, Path, goal, smooth
from scipy.spatial.transform import Rotation
from .scene import HOME

A,B,H = HALF
TURN_START=.46
TURN_END=7.36
APPROACH=7.90
VAC_START=12.24
PULL=13.34
INSPECT=17.94
BRAKE=.12
HOLD=.08
PEEL=2.10
RETRACT=7.40
FLIP_BACK=7.50
X,Y=1.324,.398
RATE=6.
RAMP=.20
INITIAL=-8.9
PRE_JOINTS=np.deg2rad([-31,-53,8,-68,-102,10,35])
READY=HOME[7:].copy()
READY[4]-=np.pi

class Segment(Path):
    def __init__(self,m,side='R',q0=None):
        self.ik=IK(m,side)
        self.q0=HOME.reshape(2,7)['LR'.index(side)] if q0 is None else q0
        self.knots=[(0.,self.q0.copy())]
    def home(self,t):
        return self.joint(t,self.q0.copy())
    def curve(self,t):
        k,q=zip(*self.knots)
        return CubicSpline(k,q,bc_type='clamped')(np.clip(t,k[0],k[-1]))

def joint_roll(dt,duration,blend=.24):
    # Integral of a raised cosine velocity ramp with a constant-rate middle.
    u=np.minimum(np.clip(dt,0,duration),np.clip(duration-dt,0,duration))
    half=np.where(u<blend,.5*(u-blend/np.pi*np.sin(np.pi*u/blend)),u-.5*blend)
    half/=duration-blend
    return np.where(dt<=duration*.5,half,1.-half)

def feed(m,desired):
    v=np.gradient(desired,DT,axis=0)
    return desired-v*m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]

def times(end):
    return np.arange(round(end/DT)+1)*DT

def grip(x,y,phi,gap=0.,z=Z+.019,*,offset,dip=17):
    c,s=np.cos(np.deg2rad(phi)),np.sin(np.deg2rad(phi))
    return goal(x-(A-.0009-.015+gap)*c-offset*s,y-(A-.0009-.015+gap)*s+offset*c,
                phi,height=z,dip=dip)

def pull(m,start,target,*,draw=.015,compression_s=.32):
    rolled=HOME[7:].copy()
    rolled[4]-=np.deg2rad(start.wrist_deg)
    p=Segment(m,q0=rolled)
    p.knots[0]=(APPROACH,rolled)
    def approach(gap):
        return target(start.x,start.y,start.phi,gap+.015)
    p.joint(9.42,np.deg2rad([-24,-39,14,-92,-99,7,19]))
    p.joint(10.48,PRE_JOINTS.copy())
    p.at(11.62,approach(.052))
    for t in np.linspace(11.62,PULL,173)[1:]:
        gap=.052*(1-smooth((t-11.62)/1.35))-.015*smooth((t-12.789)/.16)
        p.at(t,target(start.x-draw*smooth((t-12.785)/compression_s),start.y,start.phi,gap+.015))

    def sweep(u):
        angle=start.phi+(INITIAL-start.phi)*u
        px=(start.x-draw)*(1-u)+X*u
        py=start.y+(Y-start.y)*u
        return target(px,py,angle,z=Z+.019-.00045*np.sin(np.pi*u))
    for f in np.linspace(0.,1.,181)[1:]:
        # Ease the pull onto the constant velocity part, then decelerate.
        p.at(PULL+(INSPECT-PULL-.04)*f,sweep(joint_roll(f,1.,.40)))
    p.arc(INSPECT,lambda u:sweep(1),3)
    return p

def scan_angle(dt):
    if dt<RAMP:
        return INITIAL+RATE*.5*dt**2/RAMP
    return INITIAL+RATE*(dt-.5*RAMP)

def scan_target(target,phi):
    # Maintain a small inward draw through the slow scan and braking arc.
    return target(X-.00015*(phi-INITIAL),Y,phi)

def search(p,duration,target):
    for j in range(1,round(duration/.02)+1):
        sec=.02*j
        p.at(INSPECT+sec,scan_target(target,scan_angle(sec)))
    return p

def stop(p,target):
    t=p.knots[-1][0]
    start_angle=scan_angle(t-INSPECT)
    v=RATE*min(1.,(t-INSPECT)/RAMP)
    for j in range(1,13):
        u=j/12
        phi=start_angle+v*BRAKE*(u-.5*u*u)
        p.at(t+u*BRAKE,scan_target(target,phi))
    t=t+BRAKE+HOLD
    p.arc(t,lambda u:scan_target(target,phi),4)
    # Release by peeling the rows free, rotating counterclockwise when viewed
    # from robot right (+X forward, +Z up). Only compensate the spring stroke
    # while the lower row is the pivot. Withdraw after rolling clear.
    base, plate = scan_target(target,phi)
    for sec in np.arange(.02, PEEL+.001, .02):
        vent = smooth(sec/.56)
        away = smooth((sec-.56)/1.25)
        theta = np.deg2rad(5*joint_roll(sec,.56,.12) + 26*joint_roll(sec-.56,1.50,.38))
        extension = .015*vent + .005*smooth((sec-.32)/.22) + .0403*(np.sin(theta)-np.sin(np.deg2rad(5))*vent)
        xyz = base + plate @ [-extension-.032*away, -.002*vent-.030*away, 0]
        p.at(t+sec,(xyz,plate @ Rotation.from_euler('z',-theta).as_matrix()))
    p.joint(t+3.75,np.deg2rad([-22,-50,-15,-93,-130,16,-13]))
    p.joint(t+5.78,np.deg2rad([-10,-43,2,-88,-102,9,-12]))
    p.joint(t+RETRACT,READY)
    return p

def control(m,p,returning=False):
    end=p.knots[-1][0]
    t=times(end+(FLIP_BACK if returning else 0))
    right=p.curve(t)
    right[t<=APPROACH]=p.q0
    right[:,4]+=(HOME[11]-p.q0[4])*(1.-joint_roll(t-TURN_START,TURN_END-TURN_START))
    if returning:
        right[t>=end]=READY
        right[:,4]+=np.pi*joint_roll(t-end-.22,FLIP_BACK-.52)
    desired=np.tile(HOME,(len(t),1))
    desired[:,7:]=right
    cmd=feed(m,desired)
    # Do not let centred feed-forward differences anticipate a descent.
    cmd[round(APPROACH/DT),7:]=p.q0
    return cmd

CONTACT=4.78
CENTER=CONTACT+2.
BACK=CENTER+1.20
RETURN=BACK+4.50
DURATION=RETURN+2.04

def center(m, bx, by, phi):
    # Local approximation to the loaded right-cup motion, tuned with 1 ms dynamics.
    bias = min(.007, 1.326-bx)
    dx = -.0290-.57*bias+(.661+5*bias)*(by-.398)-.0102*(phi+4)
    dy = .0758+.398-by+.050*bias-.0015*(phi+4)
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))

    def target(u, gap=0.):
        stand_off = B+.024*(1-u)
        return goal(bx+dx*u+c*bias+s*stand_off,
                    by+dy*u+s*bias-c*stand_off-gap, 90+phi+5+4*u,
                    height=Z+.079, dip=-26, invert=True)

    p = Segment(m, "R")
    p.joint(1.64, np.radians([-20,-43,12,-84,89,7,-29]))
    pos, orient = target(0,.086)
    p.at(2.95, (pos+[0,0,.105], orient))
    p.at(4., target(0,.048))
    p.arc(CONTACT, lambda u: target(0,.048*(1-u)), 32)
    for f in np.linspace(0.,1.,36)[1:]:
        p.at(CONTACT+(CENTER-CONTACT)*f, target(joint_roll(f,1.,.30)))
    p.arc(BACK, lambda u: target(1,.066*u), 24)
    p.joint(BACK+2.26, np.radians([-17,-54,10,-68,91,9,-20]))
    p.joint(RETURN, HOME[7:])
    t = times(DURATION)
    q = np.tile(HOME,(len(t),1))
    q[:,7:] = p.curve(t)
    return feed(m,q)
