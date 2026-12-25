"""Short, centred shutter from measured tool speeds. No retiming."""
import cv2
import mujoco as mj
import numpy as np
from capture23.verify import project

class Shutter:
    def __init__(self, head, projection=project):
        # Derive the optical-flow proxy in scratch data. Only use these
        # velocities for the exposure integral, never for the reference pose.
        m=head.m
        d=mj.MjData(m)
        names=['suction_L','suction_R','carton']
        positions=[]
        for q in head.q:
            d.qpos[:]=q
            mj.mj_kinematics(m,d)
            xyz=np.stack([d.body(name).xpos for name in names])
            for j in range(2):
                xyz[j]+=d.body(names[j]).xmat.reshape(3,3)[:,2]*.21
            positions.append(xyz)
        pixels=projection(np.array(positions))
        self.motion=.235*np.gradient(pixels,axis=0) if len(pixels)>1 else np.zeros_like(pixels)
        self.which=np.full(len(head.studio.ids)+2,-1,np.int8)
        for k,g in enumerate(head.studio.ids):
            name=m.geom(g).name
            if name.startswith('carton_'):self.which[k]=2
            for j,side in enumerate('LR'):
                if '_'+side+'_' in name or name.endswith('_'+side):self.which[k]=j
        self.tools=pixels[:,:2]
        self.skin=len(head.studio.ids)

    def apply(self,im,idx,i):
        speeds=self.motion[i]
        if np.abs(speeds).max()<.68:
            return im
        owner=self.which[idx]
        y,x=np.nonzero(idx==self.skin)
        dist=(np.column_stack((x,y))[:,None,:]-self.tools[i])**2
        owner[y,x]=dist.sum(axis=2).argmin(axis=1)
        out=im.copy()
        for k,delta in enumerate(speeds):
            length=np.linalg.norm(delta)
            if length<.68:continue
            half=.5*delta*min(1.,6./length)
            n=int(np.ceil(np.max(abs(half))))
            trail=np.zeros((2*n+1,2*n+1),'f')
            u,v=(half[:,None]*np.linspace(-1,1,21)) + n
            for x,y in zip(u,v):
                a,b=int(x),int(y)
                for xx in {a,int(np.ceil(x))}:
                    for yy in {b,int(np.ceil(y))}:
                        trail[yy,xx]+=(1-abs(x-xx))*(1-abs(y-yy))
            kernel=trail/trail.sum()
            area=cv2.filter2D((owner==k).astype('f'),-1,kernel)>.03
            blurred=cv2.filter2D(im,-1,kernel)
            out[area]=blurred[area]
        return out
