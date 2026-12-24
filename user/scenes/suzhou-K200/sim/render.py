"""Render the full-resolution, synchronized MJCF views without changing dynamics."""
import argparse, time
import mujoco as mj
import numpy as np
from build import D,DT,SCENE,RESULTS
from optics import Render
from foundation.video import video
R=RESULTS

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=2)
    p.add_argument('--rays',type=int,default=2)
    args=p.parse_args()
    m=mj.MjModel.from_xml_path(str(SCENE));d=mj.MjData(m)
    q=np.load(R/'motion.npz')['qpos']
    engine=Render(m,args.samples,args.rays)
    screens={name:video(R/(name+'.mp4')) for name in ['head','front_fisheye','top','overview']}
    first=time.monotonic()
    try:
        for i in range(0,len(q)-1,round(.04/DT)):
            d.qpos[:]=q[i]
            mj.mj_forward(m,d)
            for name,stream in screens.items():
                img=engine.frame(d,name)
                stream.stdin.write(img.tobytes())
            if i%1000==0:print(i,round(time.monotonic()-first,1),flush=True)
    finally:
        for stream in screens.values():stream.stdin.close()
        assert not any([stream.wait() for stream in screens.values()])
