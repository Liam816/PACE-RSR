"""Calibrated head frame, measured carton outline and side-label visibility."""
from functools import lru_cache
import cv2
import numpy as np
from build import D
from onboard import MODELS,pose
import json
LABELS = json.loads((D/'turn_box/faces.json').read_text())

def project(T,xyz):
    """Forward projection for the D457 inverse Brown-Conrady ray grid in onboard.py."""
    k=MODELS['head']
    x,y,z=np.moveaxis((xyz-T[:3,3])@T[:3,:3],-1,0)
    x,y=x/z,y/z
    k1,k2,p1,p2,k3=k['distortion']
    r=x*x+y*y
    a=1+r*(k1+r*(k2+r*k3))
    x,y=x*a,y*a
    return np.stack([k['cx']+k['fx']*(x+2*p1*x*y+p2*(r+2*x*x)),
                     k['cy']+k['fy']*(y+2*p2*x*y+p1*(r+2*y*y))],-1)

def local_quad(label):
    w,h=np.array(label['size'])*.5
    up=np.array([0.,0.,1.])
    right=np.cross(up,label['normal'])
    return np.array(label['center'])+np.array([[-w,h],[w,h],[w,-h],[-w,-h]])@np.array([right,up])

def world(d,points):
    box=d.body('carton')
    return points@box.xmat.reshape(3,3).T+box.xpos

def quad(d,label):
    return project(pose(d,'head'),world(d,local_quad(label)))

@lru_cache(maxsize=1)
def vertices():
    def read(name):
        with open(D/name,'rb') as f:
            nv=np.fromfile(f,dtype='<i4',count=4)[0]
            return np.fromfile(f,dtype='<f4',count=nv*3).reshape(nv,3)
    return np.vstack([read('assets/carton/'+name+'.msh') for name in ('labels','shell','staples')]+
                     [read('turn_box/A7.msh')])

def bounds(d):
    uv=project(pose(d,'head'),world(d,vertices()))
    return np.array([uv.min(0),uv.max(0)])

def facing(d,label):
    """Horizontal error from face normal to optical centre, degrees."""
    b=d.body('carton')
    n=(b.xmat.reshape(3,3)@label['normal'])[:2]
    v=pose(d,'head')[:2,3]-b.xpos[:2]
    return np.degrees(np.arctan2(n[0]*v[1]-n[1]*v[0],n@v))

def visibility(m,d,label):
    """Ray test the inset paper surface. Only test visible meshes (no collision proxies)."""
    import mujoco as mj
    eye=pose(d,'head')[:3,3]
    target=m.geom('carton_labels' if label['source']=='scan' else 'carton_sort_A7').id
    group=np.array([0,1,0,0,0,0],np.uint8)
    hit=np.zeros(1,np.int32)
    tl,tr,br,bl=world(d,local_quad(label))
    visible=0
    for s in np.linspace(.1,.9,7):
        for t in np.linspace(.12,.88,5):
            ray=tl+s*(tr-tl)+t*(bl-tl)-eye
            ray/=np.linalg.norm(ray)
            # Match the near distance used by optics.Render.frame for the head.
            mj.mj_ray(m,d,eye+.055*ray,ray,group,True,-1,hit)
            visible+=int(hit[0]==target)
    return visible/35

def appearance(rgb,uv):
    """Light, neutral paper and printed dark detail inside the projected label."""
    H=cv2.getPerspectiveTransform(uv.astype('f'),np.array([[0,0],[63,0],[63,39],[0,39]],'f'))
    rect=cv2.warpPerspective(rgb,H,(64,40))[3:-3,4:-4]
    gray=cv2.cvtColor(rect,cv2.COLOR_RGB2GRAY)
    bright=(rect.min(2)>136)&(np.ptp(rect,axis=2)<29)
    contrast=np.percentile(gray,95)-np.percentile(gray,5)
    return float(bright.mean()),float(contrast)

FRAME_STEPS=40   # 25 Hz at 1 kHz physics
FACING_LIMIT=1.
REQUIRED=3

class Detector:
    """Project all annotated faces, then check occlusion and image evidence before accepting."""
    def __init__(self,m,labels=LABELS):
        import mujoco as mj
        from optics import Render
        self.m=m
        self.labels=labels
        self.view=mj.MjData(m)
        self.renderer=Render(m,1,1,use_preferences=False)  # Fixed sensor input to the policy.
        self.trace=[]
        self.code=None
        self.run=0
        self.frames=[]

    def update(self,i,q,*,aligned=None):
        """Single-label callers check the world pose. Other tasks use optical facing."""
        import mujoco as mj
        d=self.view
        d.qpos[:]=q
        mj.mj_forward(self.m,d)
        angles={l['face']:float(facing(d,l)) for l in self.labels}
        row=dict(step=i,errors_deg=angles,candidates=[])
        rgb=None
        candidates=[]
        for label in self.labels:
            if aligned is None:
                if abs(angles[label['face']])>FACING_LIMIT:
                    continue
            elif not aligned or abs(angles[label['face']])>=90.:
                continue
            uv=quad(d,label)
            if np.any(uv<0) or np.any(uv>[639,479]) or cv2.contourArea(uv.astype('f'))<200:
                continue
            if rgb is None:
                rgb=self.renderer.frame(d,'head')
            visible=visibility(self.m,d,label)
            paper,contrast=appearance(rgb,uv)
            item=dict(code=label['code'],visible=visible,paper=paper,contrast=contrast)
            row['candidates'].append(item)
            if visible>=.7 and paper>=.20 and contrast>=35.:
                candidates.append(item)
        best=max(candidates,key=lambda c:(c['visible'],c['paper'])) if candidates else None
        code=best['code'] if best else None
        if code!=self.code or not code:
            self.frames=[]
            self.run=0
        if code:
            self.frames.append(rgb)
            self.run+=1
        self.code=code
        row.update(match=code,consecutive=self.run)
        self.trace.append(row)
        return self.run>=REQUIRED
