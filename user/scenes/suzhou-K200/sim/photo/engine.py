"""Fixed-view optical pass, read-only with respect to solver state."""
from foundation.runtime import native_library
import hashlib, json
from pathlib import Path
import cv2
import mujoco as mj
import numpy as np
from capture23.model import XML
from capture23.solve import OUT as V1
from capture23.registration import N, sensor, MODELS
from onboard import lens
from studio import Studio, float32

SIM = Path(__file__).resolve().parents[1]
WORK = SIM/'work/photo'
OUT = V1/'photorealism'
REF = json.loads((SIM.parent/'config/reference.json').read_text())['six-view']
VOLUME = (480,640)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def validate():
    for path in (XML, V1/'capture.npz', V1/'head.mp4'):
        if sha(path)!=REF[path.name]:
            raise ValueError(f'v1.0 input differs: {path.name}')

class Head:
    sensor_name = 'head'
    def __init__(self, qpos=None, *, xml=XML, backend=None):
        self.m=m=xml if isinstance(xml, mj.MjModel) else mj.MjModel.from_xml_path(str(xml))
        self.d=mj.MjData(m)
        self.studio=Studio(m,environment_blur=2.,backend=backend)
        # Native CPU passes are scene extensions. GPU modules contain their own programs.
        self.bind_pass("depth",WORK,"head","rangePass",5)
        if qpos is None:
            with np.load(V1/'capture.npz') as a:
                self.q=a['qpos']
            assert self.q.shape==(N,m.nq)
        else:
            self.q=np.array(qpos,dtype=np.float64,copy=True)
            if (self.q.ndim!=2 or self.q.shape[1]!=m.nq or len(self.q)<1
                    or not np.isfinite(self.q).all()):
                raise ValueError('Expected a finite sequence of registered-cell poses')
        self.q.flags.writeable=False
        self.link=m.body('Link5_R').id
        self.parts=np.flatnonzero(m.geom_bodyid[self.studio.ids]==self.link)
        p,r=sensor(self.sensor_name)
        self.eye=float32(p)
        self.direction=float32(lens(MODELS[self.sensor_name],1).reshape(*VOLUME,3) @ r.T)
        self.axes=r
    def bind_pass(self, role, folder, library, symbol, arity):
        bind = getattr(self.studio.session, 'bind_pass', None)
        if bind:
            bind(role, native_library(folder, library), symbol, arity)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.studio.close()

    def pose(self,i):
        m,d,s=self.m,self.d,self.studio
        d.qpos[:]=self.q[i]
        mj.mj_forward(m,d)
        s.update(d)
        # Turn the cosmetic shell about its spindle. The correction lives in
        # the renderer's private instance matrices. MJCF and mjData are intact.
        b=d.body(self.link)
        r=b.xmat.reshape(3,3)
        rot=r@np.diag([-1.,-1.,1.])@r.T
        v=s.poses[self.parts].copy()
        v[:,:,:3]=rot@v[:,:,:3]
        v[:,:,3]=(v[:,:,3]-b.xpos)@rot.T+b.xpos
        s.poses[self.parts]=v
        return d
    def depth(self,i):
        self.pose(i)
        s=self.studio
        dist=np.empty(VOLUME,'f')
        idx=np.empty(VOLUME,'i')
        s.session.depth(s.poses, self.eye, self.direction, dist, idx)
        return dist,idx
