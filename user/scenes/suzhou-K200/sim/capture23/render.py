"""Render the third-person camera and both recorded optical models synchronously."""
import time
import numpy as np
import mujoco as mj
from optics import Render
from render import video
from .solve import OUT, XML
from .registration import N

def render():
    m=mj.MjModel.from_xml_path(str(XML))
    d=mj.MjData(m)
    q=np.load(OUT/'capture.npz')['qpos']
    assert q.shape==(N,m.nq)
    camera=Render(m,2,2)
    pipes={key:video(OUT/(key+'.mp4'),fps=30) for key in ('overview','head','front_fisheye')}
    start=time.monotonic()
    try:
        for i,pose in enumerate(q):
            d.qpos[:]=pose
            mj.mj_forward(m,d)
            for name,proc in pipes.items():
                proc.stdin.write(camera.frame(d,name).tobytes())
            if i%100==0:print(i,round(time.monotonic()-start,1),flush=True)
    finally:
        for proc in pipes.values():proc.stdin.close()
        assert not any([proc.wait() for proc in pipes.values()])

if __name__=='__main__':render()
