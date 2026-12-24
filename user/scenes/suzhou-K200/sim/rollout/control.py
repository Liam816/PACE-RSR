"""State-feedback pick/turn/square controller in the registered, fixed camera cell."""
import numpy as np
import mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from build import HALF, DT, Z, D
from capture23.registration import sensor
from capture23.verify import project
from physics import Engine
from motion import IK, goal, smooth

A,B,H=HALF
EYE=sensor('head')[0]
CENTRE=np.array([319.5,239.5])
CELL=D/'dec23.xml'
SEED=20261223
CORNERS=np.array([[x,y,z] for x in [-A,A] for y in [-B,B] for z in [-H,H]])
def spin(deg):
    a=np.radians(deg)
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def pose(q):
    xy=q[-7:-5]
    R=Rotation.from_quat(np.roll(q[-4:],-1)).as_matrix()
    yaw=np.degrees(np.arctan2(R[1,0],R[0,0]))
    return xy.copy(),yaw

def facing(xy):
    # The two large paper labels are on local +Y for this assembly.
    return 90.+np.degrees(np.arctan2(xy[1]-EYE[1],xy[0]-EYE[0]))

def visual(q):
    pos=q[...,None,-7:-4]
    R=Rotation.from_quat(np.roll(q[...,-4:],-1,axis=-1)).as_matrix()
    verts=CORNERS@R.swapaxes(-1,-2)+pos
    pixels=project(verts)
    center=(pixels.min(axis=-2)+pixels.max(axis=-2))/2
    to_eye=EYE[:2]-pos[...,0,:2]
    normal=R[...,:2,1]
    diff=np.arctan2(to_eye[...,1],to_eye[...,0])-np.arctan2(normal[...,1],normal[...,0])
    return center,(np.degrees(diff)+180)%360-180

def scene(seed=SEED):
    m=mj.MjModel.from_xml_path(str(CELL))
    x,y,a=np.random.default_rng(seed).uniform([1.271,-.399,-98],[1.324,-.316,-82])
    m.qpos0[-7:]=np.r_[x,y,Z+.00005,np.roll(Rotation.from_euler('z',a,degrees=True).as_quat(),1)]
    return m

class Controller:
    def __init__(self,m,debug=False):
        self.m=m
        self.ik=[IK(m,s) for s in 'LR']
        self.home=m.key_ctrl[0].copy().reshape(2,7)
        self.q=self.home.copy()
        self.ctrl=np.zeros((50000,14))
        self.valves=np.zeros((len(self.ctrl),2),bool)
        self.ctrl[0]=self.q.ravel()
        self.eng=Engine(m,self.ctrl)
        self.d=self.eng.d
        self.events=[]
        self.debug=debug
        self.states=np.empty((len(self.ctrl),m.nq))
    def state(self):
        return pose(self.d.qpos)
    def move(self,label,sec,targets=None,gate=(False,False),steps=40):
        # Target functions return a TCP pose or 7 joint angles per arm. The
        # only writes to the running plant are servos and the two valves.
        start=self.eng.i
        q=self.q.copy()
        samples=[q.ravel().copy()]
        for u in np.linspace(0.,1.,steps+1)[1:]:
            if targets:
                for h,fn in targets.items():
                    p=fn(smooth(u))
                    q[h]=self.ik[h].fit(q[h],p) if isinstance(p,tuple) else p
            samples.append(q.ravel().copy())
        spline=CubicSpline(np.linspace(0.,1.,steps+1),samples,bc_type='clamped')
        sec=max(sec,np.max(abs(spline(np.linspace(0,1,501),1)))/2.65)
        n=round(sec/DT)
        s=np.arange(n)/n
        end=start+n
        if end>=len(self.ctrl):raise RuntimeError('Rollout exceeded the control horizon')
        self.ctrl[start:end]=spline(s)-spline(s,1)/(n*DT)*self.m.actuator_biasprm[:,2]/self.m.actuator_gainprm[:,0]
        self.valves[start:end]=gate
        self.q=q
        self.events.append((start,label))
        for j in range(start,end):
            self.states[j]=self.d.qpos
            self.eng.step(gate)
        self.states[end]=self.d.qpos
        if self.debug:
            p,angle=visual(self.d.qpos)
            print(f'{self.d.time:.3f}s {label}  {self.eng.sealed.sum()} seals  '
                  f'centre {p.round(1)}  angle error {angle:+.2f}°')
    def joints(self,label,sec,ends):
        self.move(label,sec,{j:lambda u,j=j:(1-u)*self.q[j]+u*ends[j] for j in ends})

    def take(self):
        self.move('初始位姿',.55)
        xy,yaw=self.state()
        roll=np.deg2rad([-11,-40,20,-73,-94,2,-9])
        self.joints('右腕翻转',2.28,{1:roll})
        off=-.076
        stop=14.
        mid=np.array([1.244,.490])
        def short(xy,yaw,gap=0.):
            return goal(*(xy+spin(yaw)@[-A+.001-gap,off]),yaw,height=.803,dip=10)
        pre=self.ik[1].fit(np.deg2rad([-32,-60,8,-55,-100,15,16]),short(xy,yaw,.062))
        self.joints('接近短边',1.45,{1:pre})
        self.move('贴合短边',.73,{1:lambda u:short(xy,yaw,.062*(1-u))})
        self.move('右手吸附',.32,gate=(False,True))
        if self.eng.sealed[1].sum()<5:raise RuntimeError('Insufficient grip')
        def carry(u):
            a=yaw+(stop-yaw)*u
            pos=xy*(1-u)+mid*u
            pos[0]+=.017*np.sin(np.pi*u)
            return short(pos,a)
        self.move('吸持转箱',3.85,{1:carry},(False,True),110)
        self.move('稳定吸持',.17,gate=(False,True))
        self.move('关阀卸压',.56,{1:lambda u:short(mid,stop,.016*u)})
        self.move('右腕退出',.51,{1:lambda u:short(mid,stop,.016+.057*u)})
        def up(u):
            xyz,R=short(mid,stop,.073+.024*u)
            xyz[2]+=.306*u
            return xyz,R
        self.move('右腕上提',1.05,{1:up})
        self.joints('右腕换向',1.13,{1:np.deg2rad([-10,-43,1,-87,-105,12,-13])})
        self.joints('右腕回位',2.45,{1:self.home[1]})

    def turn(self):
        xy,yaw=self.state()
        offset=np.array([-.078,.018])
        desired=np.array([1.230,.4876])
        sweep=facing(desired)-yaw
        def lid(angle,centre,gap=0.):
            s=spin(angle-71.)[:,0]
            z=np.r_[s,0.]
            n=np.array([0.,0.,-1.])
            return np.r_[centre+spin(angle)@offset,Z+H+gap],np.stack([n,np.cross(z,n),z],axis=1)
        pre=self.ik[0].fit(np.deg2rad([18,-74,23,-43,10,-41,35]),lid(0,xy,.08))
        self.joints('左臂接力',1.95,{0:pre})
        self.move('贴合箱盖',.79,{0:lambda u:lid(0,xy,.08-.081*u)})
        self.move('左手吸附',.16,{0:lambda u:lid(0,xy,-.001-.016*u)},(True,False))
        self.move('稳定吸持',.26,gate=(True,False))
        if self.eng.sealed[0].sum()<5:raise RuntimeError('Insufficient top seal')
        self.move('标签面转向',3.07,{0:lambda u:lid(sweep*u,xy*(1-u)+desired*u,-.017)},(True,False),95)
        # Correct residual rotation from slip, shear and servo compliance.
        for _ in range(4):
            self.move('检查朝向',.16,gate=(True,False))
            error=visual(self.d.qpos)[1]
            if abs(error)<.35:break
            delta=np.clip(error,-3.,3.)
            self.move('微调朝向',.52,{0:lambda u:lid(sweep+delta*u,desired,-.017)},(True,False))
            sweep+=delta
        else:raise RuntimeError('Label normal did not reach the camera')
        self.aligned=self.eng.i
        self.move('关阀卸压',.56,{0:lambda u:lid(sweep,desired,-.017+.016*u)})
        self.move('左腕退出',.39,{0:lambda u:lid(sweep,desired,-.001+.026*u)})
        self.move('左腕上提',1.58,{0:lambda u:lid(sweep-49*u,desired+np.array([-.135,.145])*u,.025+.24*u)})
        self.joints('左腕回位',2.05,{0:self.home[0]})

    def square(self):
        xy,yaw=self.state()
        # Stop before the raised far rail. The lateral coordinate centres
        # the projected outline at that depth with the +Y face towards the eye.
        from scipy.optimize import brentq
        def lateral(y):
            p=np.array([1.448,y])
            uv,_=visual(np.r_[p,Z,np.roll(Rotation.from_euler('z',facing(p),degrees=True).as_quat(),1)])
            return uv[0]-CENTRE[0]
        target=np.array([1.448,brentq(lateral,.41,.56)])
        def hand(h,u,gap,lift=0.):
            centre=(1-u)*xy+u*target
            aim=spin((yaw-90)*(1-u)+(facing(target)-90)*u)
            side=1 if h==0 else -1
            angle,dip=38,10.
            reach=.11*np.cos(np.radians(dip))+.0403*np.sin(np.radians(dip))
            lead=reach*np.sin(np.radians(angle))+.02015*(1-np.cos(np.radians(angle)))
            p=centre+aim@np.array([-B-lead-gap,.178*side])
            return goal(*p,angle*side+np.degrees(np.arctan2(aim[1,0],aim[0,0])),
                        hand='LR'[h],height=Z+.045+lift,dip=-dip*side)
        seeds=np.deg2rad([[35,-65,5,-75,117,16,-7],[-35,-65,-5,-75,-117,16,7]])
        pre={k:ik.fit(seeds[k],hand(k,0,.085,.328)) for k,ik in enumerate(self.ik)}
        high={0:np.deg2rad([19,-43,2,-87,109,12,10]),1:np.deg2rad([-19,-43,-2,-87,-109,12,-10])}
        self.joints('双腕换向',2.67,high)
        self.joints('双臂准备',1.33,pre)
        def pair(label,duration,fn):
            self.move(label,duration,{h:lambda v,h=h:hand(h,*fn(v)) for h in range(2)},steps=65)
        pair('双腕下降',1.24,lambda u:(0,.085,.328*(1-u)))
        pair('贴近箱面',.74,lambda u:(0,.085*(1-u)))
        pair('居中拨正',1.97,lambda u:(u,-.001*u))
        pair('松开箱面',.70,lambda u:(1,-.001+.073*u))
        pair('双腕上提',1.34,lambda u:(1-u,.072+.013*u,.328*u))
        self.joints('双臂撤离',1.34,high)
        self.joints('双臂回位',2.82,{h:self.home[h] for h in range(2)})
        self.move('完成',1.1)

if __name__=='__main__':
    c=Controller(scene(),True)
    c.take()
    c.turn()
    c.square()
