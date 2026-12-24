"""Task-space retargeting of the measured episode to the GLB workcell."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from build import HALF,START_Y,DT,Z,HOME,START_X,DEFORM
A,B,H=HALF
def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*x*(10+x*(-15+6*x))

def pad(angle,dip=10):
    # Tool frame columns: vacuum normal, row axis, long axis.
    h=np.deg2rad(angle);v=np.deg2rad(dip)
    n=np.array([np.cos(h),np.sin(h),0])
    z=np.array([-np.sin(h),np.cos(h),0])*np.cos(v)-[0,0,np.sin(v)]
    return np.stack([n,np.cross(z,n),z],axis=1)

def goal(x,y,angle,hand='R',height=Z,dip=10,invert=False):
    r=pad(angle,dip)
    if (hand=='L') != invert: r[:,1:]*=-1
    return np.array([x,y,height]),r
class IK:
    def __init__(self,m,side):
        self.m=m;self.side=side
        self.d=mj.MjData(m)
        self.offset=m.joint('Joint1_'+side).qposadr[0]
        self.ids=slice(self.offset,self.offset+7)
        self.b=m.body('suction_'+side).id
        self.local=m.site('pad_'+side).pos
        self.lim=m.jnt_range[self.ids]
        self.J=np.empty((6,m.nv))
    def home(self):
        return HOME.reshape(2,7)['LR'.index(self.side)].copy()
    def pose(self,q,jac=False):
        m=self.m;d=self.d;d.qpos[self.ids]=q
        mj.mj_kinematics(m,d)
        R=d.xmat[self.b].reshape(3,3)
        p=d.xpos[self.b]+R@self.local
        if jac:
            mj.mj_comPos(m,d)
            mj.mj_jac(m,d,self.J[:3],self.J[3:],p,self.b)
        return p,R.copy()
    def fit(self,q,target):
        p,R=target
        q=q.copy()
        for i in range(65):
            c,U=self.pose(q,True)
            e=np.r_[p-c,Rotation.from_matrix(R@U.T).as_rotvec()]
            if np.linalg.norm(e)<3e-7:return q
            J=self.J[:,self.ids]
            w=np.clip(np.minimum(self.lim[:,1]-q,q-self.lim[:,0])/.19,.005,1.)**2
            step=(J.T*w[:,None])@np.linalg.solve((J*w)@J.T+np.eye(6)*1e-6,e)
            q=np.clip(q+step/max(1.,abs(step).max()/.16),self.lim[:,0]+.015,self.lim[:,1]-.015)
        raise ValueError((self.side,p.round(3),R[:,0].round(2),e.round(3),np.rad2deg(q).round(2)))

class Path:
    def __init__(self,m,side):
        self.ik=IK(m,side)
        self.knots=[(0.,self.ik.home())]
    def joint(self,t,q):
        assert t>self.knots[-1][0]
        self.knots.append((t,q))
        return self
    def home(self,t):
        return self.joint(t,self.ik.home())
    def at(self,t,target):
        return self.joint(t,self.ik.fit(self.knots[-1][1],target))
    def arc(self,t,fn,n=60):
        t0=self.knots[-1][0]
        for i in range(1,n+1):
            u=i/n
            self.at(t0+(t-t0)*u,fn(smooth(u)))
        return self
    def values(self,t):
        k,q=zip(*self.knots)
        return CubicSpline(k,q,bc_type='clamped')(np.clip(t,k[0],k[-1]))
VAC_START=4.36
VALVE_OFF=7.84 if DEFORM else 8.0
VENT=.56 if DEFORM else 0.
VAC_STOP=round(VALVE_OFF+VENT,6)
END_X=1.397 if DEFORM else 1.381
END_Y=.298
DIP=4
OFFSET=.023
def sweep(u):
    # Leave enough deck under the near corner while crossing the seam.
    phi=90*smooth((u-.235)/.765)
    s,c=np.sin(np.radians(phi)),np.cos(np.radians(phi))
    x=START_X+(END_X-START_X)*u
    y=START_Y+(END_Y-START_Y)*u+.046*s*s*4*u*(1-u)
    return goal(x-(A-.0009)*s+OFFSET*c,y+(A-.0009)*c+OFFSET*s,phi-90,
                height=Z-.00045*np.sin(np.pi*u)**.5,dip=DIP)

def take(m):
    p=Path(m,'R')
    roll=np.deg2rad([-3,-55,10,-65,145,-18,0])
    p.home(.18).joint(2.36,roll)
    p.at(3.73,goal(START_X+OFFSET,START_Y+A+.043,-90,dip=DIP))
    p.arc(4.48,lambda u:goal(START_X+OFFSET,START_Y+A+.043-.0439*u,-90,dip=DIP),20)
    p.arc(4.78,lambda u:sweep(0),6)
    if DEFORM:
        p.arc(7.79,sweep,120)
        p.arc(VALVE_OFF,lambda u:sweep(1),3)
        # Back away as the vent opens, so recovery takes up the space the
        # plate vacates instead of pushing a light carton off its resting point.
        def withdraw(distance):
            return goal(END_X-A+.0009-distance,END_Y+OFFSET,0,dip=DIP)
        p.arc(VAC_STOP,lambda u:withdraw(.016*u),24)
        p.arc(8.86,lambda u:withdraw(.016+.048*u),16)
    else:
        p.arc(7.89,sweep,120)
        p.arc(8.1,lambda u:sweep(1),8)
        p.arc(8.65,lambda u:goal(END_X-A+.0009-.064*u,END_Y+OFFSET,0,dip=DIP),16)
    p.joint(9.68,np.deg2rad([-5,-43,18,-102,151,20,-4]))
    p.joint(10.62,np.deg2rad([-4,-50,12,-71,118,0,-6]))
    p.home(12.7)
    return p

def commands(m,l,r,T):
    t=np.arange(round(T/DT)+1)*DT
    cmd=np.c_[l.values(t),r.values(t)]
    return cmd-np.gradient(cmd,DT,axis=0)*m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]

def push(r):
    # Start the second quarter turn from the long side.
    def stroke(u,gap=0.):
        return goal(1.340-.020*u, END_Y-B+.255*u-gap,90+10*u,
                    height=Z+.005,dip=-6,invert=True)
    r.at(13.92,stroke(0,.065))
    r.arc(14.50,lambda u:stroke(0,.065*(1-u)),15)
    r.arc(15.90,stroke)
    r.arc(16.48,lambda u:stroke(1,.080*u),20)
    r.home(17.94)

def left_push(l):
    # Use shear at the carton lid. This is the nominal compression command
    # before compliance of the servo, the cup envelopes and the deck.
    compression=.015 if DEFORM else .0046
    def stroke(u,gap=0.):
        a=np.deg2rad((-74+88*u) if DEFORM else (-62.2+76.2*u))
        long_axis=np.array([np.cos(a),np.sin(a),0])
        normal=np.array([0,0,-1])
        frame=np.column_stack([normal,np.cross(long_axis,normal),long_axis])
        return np.array([1.188+(1.185-1.188)*u,.611+(.401-.611)*u,
                         Z+H-compression+gap]),frame
    l.knots[0]=(14.42,l.ik.home())
    l.at(16.31,stroke(0,.069))
    l.arc(16.74,lambda u:stroke(0,compression+.0004+(.069-compression-.0004)*(1-u)),14)
    l.arc(17.,lambda u:stroke(0,(compression+.0004)*(1-u)),10)
    l.arc(18.95,stroke,80)
    l.arc(19.49,lambda u:stroke(1,.085*u),16)
    l.joint(20.42,np.deg2rad([-19,-82,-5,-47,53,0,-29]))
    l.home(21.91)

def align(r):
    # Slide along the approaching short edge and straighten the carton.
    def stroke(u,gap=0.):
        return goal(1.165+(1.364-1.165)*u,.250+(.340-.250)*u-gap,
                    80+(11.5 if DEFORM else 11)*u,height=Z+.007,dip=-4,invert=True)
    r.at(19.44,stroke(0,.067))
    r.arc(19.97,lambda u:stroke(0,.067*(1-u)),15)
    r.arc(21.18,stroke)
    r.arc(21.88,lambda u:stroke(1,.098*u),22)
    r.home(23.48)

def plan(m):
    r=take(m)
    l=Path(m,'L')
    push(r)
    left_push(l)
    align(r)
    return commands(m,l,r,24.)
