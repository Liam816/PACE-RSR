"""Clean head observations from rollout poses with scene-dependent gain."""
import subprocess
from time import monotonic

import cv2
import numpy as np
from photo.render import Camera
from .review import OUT, FF, FPS, check_stream


def render():
    cv2.setNumThreads(1)
    with np.load(OUT/'episode.npz',allow_pickle=False) as f:
        q=f['qpos']
    # Exposure responds to coverage of the bright steel strip. No frame
    # alignment or recorded robot motion drives this simulated exposure.
    demand=1.+.099*np.exp(-np.square((q[:,-6]-.54)/.235))
    gain=demand.copy()
    for i in range(1,len(q)):
        gain[i]=.92*gain[i-1]+.08*demand[i]
    cam=Camera(q,gain.__getitem__)
    tmp=OUT/'head.tmp.mp4'
    args=[str(FF/'ffmpeg'),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','640x480','-framerate',str(FPS),'-i','-','-vf',
          'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
          '-crf','12','-threads','3','-g','60','-preset','fast','-colorspace','bt709',
          '-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
          '-movflags','+faststart','-movie_timescale','90000',str(tmp)]
    start=monotonic()
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        for i in range(len(q)):
            rgb,_=cam.image(i)
            enc.stdin.write(rgb.tobytes())
            if (i+1)%100==0 or i==len(q)-1:
                print(f'Head {i+1}/{len(q)}  {monotonic()-start:.1f} s',flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Could not encode the sensor video')
    check_stream(tmp,(640,480),len(q))
    tmp.replace(OUT/'head.mp4')


if __name__=='__main__':
    render()
