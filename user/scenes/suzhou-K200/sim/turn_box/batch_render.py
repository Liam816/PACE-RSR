"""Photorealistic head stream and matching observations for every saved attempt."""
import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np

from photo.engine import sha
from foundation.video import encoder_args
from photo import sensors
from rollout.review import FF, FPS, check_stream
from .batch import OUT, save
from .kvdb import sample_steps


def render(folder,*,preview=None):
    print('Rendering',folder.name,flush=True)
    info=json.loads((folder/'summary.json').read_text())
    n=max(1,round(info['duration_s']*FPS))
    with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
        tick = sample_steps(data['time'])
        if len(tick) != n:
            raise ValueError(f'Head video duration disagrees with the trajectory in {folder}')
        obs={key:data[key][tick] for key in
             ('time','qpos','qvel','ctrl','valves','compression','lateral','sealed',
              'cup_force','vac_force','hit','yaw','tilt','supported','touch')}
    np.savez_compressed(folder/'observations.npz',tick=tick,pts=np.arange(n)/FPS,**obs)
    q=obs['qpos']
    cam=sensors.camera('top', q, folder/'scene.xml')
    indices=np.arange(n)
    prefix=""
    if preview is not None:
        # Keep exposure and optical flow on the true 30 Hz source clock.
        # The shortened stream must never be paired with training actions.
        indices=np.minimum(preview,n-1)
        n=len(indices)
        prefix="preview-"
    tmp=folder/(prefix+'head.tmp.mp4')
    args=[str(FF/'ffmpeg'),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','640x480','-framerate',str(FPS),'-i','-','-vf',
          'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
          *encoder_args(FF/'ffmpeg', crf=12, threads=3),'-g','60','-colorspace','bt709',
          '-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
          '-movflags','+faststart','-movie_timescale','90000',str(tmp)]
    start=monotonic()
    with cam, subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        for i in range(n):
            rgb,_=cam.image(int(indices[i]))
            enc.stdin.write(rgb.tobytes())
            if (i+1)%200==0 or i==n-1:
                print(f'{folder.name} {i+1}/{n}  {monotonic()-start:.1f} s',flush=True)
        enc.stdin.close()
        if enc.wait():
            raise subprocess.CalledProcessError(enc.returncode, enc.args)
    check_stream(tmp,(640,480),n)
    tmp.replace(folder/(prefix+'head.mp4'))
    if preview is not None:
        save(folder/'preview-video.json',dict(indices=indices,ticks=tick[indices],fps=FPS))
        return
    save(folder/'video.json',dict(alignment=sensors.signature("top"),width=640,height=480,fps=FPS,frames=n,last_tick=int(tick[-1]),
        sha256={f:sha(folder/f) for f in ('trajectory.npz','observations.npz','scene.xml','head.mp4')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=OUT)
    p.add_argument('--only',type=int,nargs='+',choices=range(1,10),default=range(1,10))
    args=p.parse_args()
    cv2.setNumThreads(1)
    for index in args.only:
        render(args.folder/f'{index:02d}')
