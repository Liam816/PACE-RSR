"""Compare two timing profiles, holding the pose and other action draws fixed."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw
from .batch_render import Camera, empty_cell
from .mosaic import FF, GOLD, INK, MUTED, WHITE, BAR, label

FPS=15


def render(roots,slots,out):
    cv2.setNumThreads(1)
    cams=[]
    rows=[]
    for root in roots:
        for slot in slots:
            folder=root/f'{slot:02d}'
            rows.append(json.loads((folder/'summary.json').read_text()))
            with np.load(folder/'trajectory.npz') as d:
                q=d['qpos'][np.arange(300,660)*1000//30]
            demand=1.+.099*np.exp(-np.square((q[:,-6]-.54)/.235))
            gain=demand.copy()
            for i in range(1,len(q)):
                gain[i]=.92*gain[i-1]+.08*demand[i]
            cams.append(Camera(q,gain.__getitem__,cell=empty_cell,xml=folder/'scene.xml'))
    for a,b in zip(rows[:3],rows[3:],strict=True):
        assert a['start']==b['start'] and a['seed']==b['seed']
        for field in ('offset','wrist','preload','wait','approach_error','seal_error'):
            assert a['motion'][field]==b['motion'][field]
    w,h=1920,1180
    base=Image.new('RGB',(w,h),INK)
    g=ImageDraw.Draw(base)
    label(g,26,41,'K200',32,650,WHITE,latin=True)
    label(g,156,40,'同一初态下的起转时机',29,620)
    label(g,548,40,'每列使用相同的动作种子　 /　ΔY 为手爪转过 30° 时的腕部净位移',21,470,MUTED)
    label(g,1894,40,'原速　·　15 fps',20,500,MUTED,'rm')
    for i,r in enumerate(rows):
        x=640*(i%3)
        y=80+550*(i//3)
        g.rectangle((x+1,y,x+639,y+69),fill=BAR)
        label(g,x+20,y+35,('常规起转','提前起转')[i//3],22,600,GOLD)
        label(g,x+145,y+35,f"#{r['seed']}　{r['cups']}/14 杯　 ΔJ5 {r['j5_delta']:+.1f}°",20,470,WHITE)
        label(g,x+617,y+35,f"ΔY  {r['tcp_y_at_30deg_mm']:+.0f} mm",21,560,WHITE,'rm')
    args=[str(FF/'ffmpeg'),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
          '-framerate',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p',
          '-c:v','libx264','-crf','15','-preset','fast','-threads','3','-colorspace','bt709',
          '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(out)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        for j in range(0,360,2):
            frame=base.copy()
            label(ImageDraw.Draw(frame),1580,41,f'{10+j/30:05.2f} s',24,540,GOLD,'rm',True)
            for i,cam in enumerate(cams):
                rgb,_=cam.image(j)
                frame.paste(Image.fromarray(rgb),(640*(i%3),150+550*(i//3)))
            enc.stdin.write(frame.tobytes())
            if j%60==0:
                print(j//2,'/',180,flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Encoding failed')
    stream=cv2.VideoCapture(str(out))
    assert int(stream.get(cv2.CAP_PROP_FRAME_COUNT))==180
    assert stream.get(cv2.CAP_PROP_FPS)==FPS
    assert sum(stream.grab() for _ in range(181))==180
    stream.release()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('matched',type=Path)
    ap.add_argument('early',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--slots',nargs=3,type=int,default=(4,6,7))
    args=ap.parse_args()
    render((args.matched,args.early),args.slots,args.out)
