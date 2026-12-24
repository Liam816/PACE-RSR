"""Retarget the recorded wrist poses to the delivered 5+4+5 tools."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
import mujoco as mj

from build import AJ, DEFORM, HALF, FIT
from .registration import feedback, N, smooth

# Nominal pad layout and capsule end-centres in the plate frame.
PITCH,ROW=np.array(FIT['shared_pitch_mm'])*.001
LAYOUT=np.array([[0,y,(j-(n-1)/2)*PITCH] for y,n in [(ROW,5),(0,4),(-ROW,5)] for j in range(n)])
RAD=.02015
SPHERES=LAYOUT-[RAD,0,0]
def fk(m,q):
    pos=np.zeros((N,2,3));rot=np.zeros((N,2,3,3))
    d=mj.MjData(m)
    for i,u in enumerate(q):
        d.qpos[AJ]=u
        mj.mj_kinematics(m,d)
        for h,s in enumerate('LR'):
            b=d.body('suction_'+s)
            rot[i,h]=b.xmat.reshape(3,3)
            pos[i,h]=b.xpos+rot[i,h]@m.site('pad_'+s).pos
    return pos,rot

def gap(p,r,b,R):
    v=np.einsum('...ji,...jk->...ik',R,r)
    local=np.einsum('...ji,...j->...i',R,p-b)
    pts=local[...,None,:]+SPHERES@v.swapaxes(-1,-2)
    diff=pts-np.clip(pts,-HALF,HALF)
    n=np.linalg.norm(diff,axis=-1)
    delta=diff/np.maximum(n[...,None],1.e-8)
    return n-RAD, delta@v

def targets(m,q):
    p,r=fk(m,q)
    calibrated=p.copy()
    for h in [0,1]:
        calibrated[:,h]+=r[:,h]@([.155286,.003426*(1-2*h),FIT['pad_center_in_TCP_m'][2]]-np.array(FIT['pad_center_in_TCP_m']))
    return calibrated,r

def task_targets(m,b,R):
    q=feedback()
    p,r=targets(m,q)
    k=np.arange(N)
    # The measured short-edge grip is off-centre. Use the box frame to suppress
    # small sensor-registration errors which otherwise alternate gaps and overlap.
    rel=R.transpose(0,2,1)@r[:,1]
    offsets=np.einsum('nji,nj->ni',R,p[:,1]-b)
    x=smooth((k-363)/33)
    z=smooth((k-462)/100)
    shift=smooth((k-557)/32)
    # Contact pressure builds after touch, while the wrist still advances.
    drive=-HALF[0]+(.0015+.012*x+.0018*shift)*DEFORM
    local=np.stack([drive,-.106+.0006*z,.037-.0004*z],1)
    grip=np.stack([-103.5-1.2*z,.4-1.1*z,1.1-1.8*z],1)
    gain=smooth((k-321)/60)*(1-smooth((k-585)/35))
    rot=Rotation.from_euler('XYZ',grip,degrees=True).as_matrix()
    delta=Rotation.from_matrix(rel.transpose(0,2,1)@rot).as_rotvec()
    r[:,1]=r[:,1]@Rotation.from_rotvec(delta*gain[:,None]).as_matrix()
    p[:,1]+=np.einsum('nij,nj->ni',R,(local-offsets)*gain[:,None])
    # Phase windows selected from observed contacts. Correct the wrist towards
    # the closest point on the tracked carton, without rendering through it.
    for h,phases in [
        (0,[(1226,1233,1264,1285),(1347,1358,1402,1408),(1702,1712,1734,1745)]),
        (1,[(1063,1070,1096,1107),(1467,1476,1494,1505),(1534,1544,1582,1594)])]:
        blend=np.maximum.reduce([smooth((k-start)/(on-start))*smooth((end-k)/(end-off))
                                 for start,on,off,end in phases])
        for _ in range(4):
            dist,axis=gap(p[:,h],r[:,h],b,R)
            arg=dist.argmin(1)
            normal=(r[:,h]@axis[k,arg,:,None])[:,:,0]
            g=dist[k,arg]
            # Leave the measured depth unchanged when it is already plausible.
            depth=.005 if DEFORM else 0.
            corr=np.maximum(-g-(.009 if DEFORM else 0),0)-np.minimum(np.maximum(g+depth,0),.014)*blend
            if h==1:corr[:590]=0.
            p[:,h]+=gaussian_filter1d(normal*corr[:,None],1.8,axis=0)
    # At oblique pushes the rail can reach a box edge before the cups. Project
    # the target away from the face if the rigid housings would intersect.
    for h,s in enumerate('LR'):
        g=m.geom('shell_'+s+'_rail')
        rel=g.pos-m.site('pad_'+s).pos
        A=r[:,h]
        axes=np.concatenate([A,R],axis=2)
        radii=(abs(A.transpose(0,2,1)@axes)*g.size[None,:,None]).sum(1)+(abs(R.transpose(0,2,1)@axes)*HALF[None,:,None]).sum(1)
        for _ in range(4):
            signed=np.einsum('nij,ni->nj',axes,p[:,h]+A@rel-b)
            gaps=abs(signed)-radii
            which=gaps.argmax(1)
            v=axes[k,:,which]*np.sign(signed[k,which,None])
            c=np.maximum(0,.003-gaps[k,which])
            p[:,h]+=gaussian_filter1d(v*c[:,None],1.5,axis=0)
    return p,r

def retarget(m,b,R):
    q=feedback()
    p,r=task_targets(m,b,R)
    d=mj.MjData(m)
    d.qpos[AJ]=q[0]
    sol=q.copy()
    J=np.zeros((6,m.nv))
    for h,s in enumerate('LR'):
        idx=AJ[7*h:7*h+7]
        margin=m.jnt_range[idx]
        id=m.body('suction_'+s).id
        for i in range(N):
            now=q[i,7*h:7*h+7].copy()
            for _ in range(12):
                d.qpos[idx]=now
                mj.mj_kinematics(m,d)
                mj.mj_comPos(m,d)
                O=d.xmat[id].reshape(3,3)
                P=d.xpos[id]+O@m.site('pad_'+s).pos
                mj.mj_jac(m,d,J[:3],J[3:],P,id)
                err=np.r_[p[i,h]-P,Rotation.from_matrix(r[i,h]@O.T).as_rotvec()*.24]
                if np.linalg.norm(err)<2e-6:break
                jac=J[:,idx]
                jac[3:]*=.24
                weight=np.clip(np.minimum(now-margin[:,0],margin[:,1]-now)/.22,.025,1.)**2
                dq=(jac.T*weight[:,None])@np.linalg.solve((jac*weight)@jac.T+np.eye(6)*.00024,err)
                now=np.clip(now+dq/max(1.,abs(dq).max()/.09),margin[:,0]+.008,margin[:,1]-.008)
            sol[i,7*h:7*h+7]=now
    sol=q+gaussian_filter1d(sol-q,1.4,axis=0)
    actual,ar=fk(m,sol)
    print('IK error mm',np.quantile(np.linalg.norm(actual-p,axis=2)*1000,[.5,.95,.99,1]))
    print('q delta deg',np.quantile(abs(np.degrees(sol-q)),[.5,.95,.99,1]))
    print('max step',np.abs(np.diff(sol,axis=0)).max(),np.unravel_index(np.abs(np.diff(sol,axis=0)).argmax(),sol[:-1].shape))
    return sol
