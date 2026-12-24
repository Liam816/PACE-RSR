"""Register the calibrated sensor rig, box top and two wrist tools to the recording."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from build import D, TABLE, HALF
from onboard import MODELS,unproject
from motion import smooth
from .source import WORK as DIR

MODELS['head'].update(fx=388.93255615234375,fy=388.773193359375)

HEIGHT=1.324
N=2033
WORLD=Rotation.from_euler('z',.01).as_matrix()
OFFSET=np.array([.05500805,.46939003,HEIGHT-1.0325])
T={k:np.array(v['T_chassis_optical']) for k,v in json.loads((D/'capture23'/'extrinsics.json').read_text()).items() if k in MODELS}

def sensor(key):
    p=T[key]
    return WORLD@p[:3,3]+OFFSET,WORLD@p[:3,:3]

def rays(uv):
    p,R=sensor('head')
    return unproject(MODELS['head'],uv[...,0],uv[...,1])@R.T

def locate(uv,height):
    p,R=sensor('head')
    r=rays(uv)
    return p+r*((height-p[2])/r[...,2])[...,None]

def table():
    pixels=np.array([[32,378],[149,244],[530,251],[636,410]])
    pts=locate(pixels,TABLE)[:,:2]
    xy=np.array([[-1,1],[1,1],[1,-1],[-1,-1]])*[.72118/2,1.52118/2]
    def fun(x):
        r=Rotation.from_euler('z',x[2]).as_matrix()[:2,:2]
        return ((xy@r.T+x[:2]-pts)*[[1,1],[.9,.9],[.7,.7],[1,1]]).ravel()
    opt=least_squares(fun,[1.31,.5,.03])
    return opt.x

def box():
    c=np.load(DIR/'track.npz')['corners_px']
    a,b,h=HALF
    xy=locate(c,TABLE+2*h)
    # r is +box X, pointing from initial left short side to the right.
    r=(xy[:,2]+xy[:,3]-xy[:,0]-xy[:,1])/2
    yaw=np.unwrap(np.arctan2(r[:,1],r[:,0]))
    k=np.arange(N)
    # In the venting sequence the near edge pitches up about the far bottom edge.
    pitch=np.zeros(N)
    sel=np.arange(550,650)
    far=xy[sel,2:].mean(1)
    for _ in range(8):
        close=locate(c[sel,:2],(TABLE+2*h*np.cos(pitch[sel])+2*a*np.sin(pitch[sel]))[:,None]).mean(1)
        err=np.linalg.norm(close-far,axis=1)-2*a*np.cos(pitch[sel])
        pitch[sel]=np.clip(pitch[sel]-err/1.35,0,.15)
    pitch*=smooth((k-550)/40)*smooth((650-k)/6)
    pitch=gaussian_filter1d(pitch,1.1)
    Z=TABLE+h*np.cos(pitch)+a*np.sin(pitch)
    R=Rotation.from_euler('ZY',np.c_[yaw,pitch]).as_matrix()
    corner=np.array([[-a,b,h],[-a,-b,h],[a,-b,h],[a,b,h]])
    vec=corner@R.transpose(0,2,1)
    pos=(locate(c,Z[:,None]+vec[:,:,2])-vec).mean(1)
    pos[:,2]=Z
    return pos,R,yaw,pitch

def feedback(cam='head'):
    d=np.load(DIR/'record.npz')
    ts=d['observation.source_time'][:,0]
    tc=d['observation.camera_time'][:,int(cam!='head')]-MODELS[cam]['host_read_minus_pose_ms']*.001
    q=CubicSpline(ts,d['observation.state'],axis=0)(np.clip(tc,*ts[[0,-1]]))
    return q
