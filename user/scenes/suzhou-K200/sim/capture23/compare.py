"""Six synchronized views. Each 4:3 source keeps its full field of view."""
import argparse
from functools import lru_cache
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from fonts import font

from render import video
from .registration import N
from .model import BASE
from .solve import OUT
from .wrist import MOVIE as WRIST

MOVIE = OUT/'K200-six-views.mp4'
W,H = 2560,1440
TW,TH = 800,600
BG,WHITE,SUB,LINE,ORANGE = '#080808','#f5f5f5','#aaaaaa','#353535','#ff9f0a'
# detail.py uses the original ordering for its paired head-camera crops.
SOURCES = [OUT/'overview.mp4', OUT/'head.mp4', OUT/'front_fisheye.mp4',
           BASE/'videos/observation.images.head/chunk-000/file-000.mp4',
           BASE/'videos/observation.images.fisheye_1/chunk-000/file-000.mp4', WRIST]
NAMES = ['overview','sim_head','sim_fisheye','real_head','real_fisheye','right_wrist']
PLACES = [(x,y,TW,TH) for x,y in [(1700,110),(880,110),(880,730),
                                   (60,110),(60,730),(1700,730)]]
CAPTIONS = [('cube','仿真','第三人称'), ('cube','仿真','头部高清'), ('cube','仿真','前鱼眼'),
            ('camera','实拍','头部高清'), ('camera','实拍','前鱼眼'), ('zoom','仿真','右手吸盘')]
EVENTS = [(55,'初始姿态'),(320,'右腕翻转与接近'),(365,'贴近纸箱短边'),(435,'右手吸附'),
          (565,'吸持转向'),(583,'关阀卸压'),(647,'关阀后保持接触'),(695,'右腕撤离与回弹'),
          (1059,'换向与再接近'),(1115,'右手侧推'),(1228,'左右手交接'),(1304,'左手推转箱角'),
          (1352,'左手调整位置'),(1411,'左手继续推转'),(1468,'右手接近短边'),
          (1606,'右手回推校正'),(1703,'左手再接近'),(1757,'左手微调'),(1910,'双臂回位'),(N,'完成')]
KEYS = [0,510,605,741,1083,1385,1477,1554]


def text(g,x,y,s,size=27,weight=500,color=WHITE,anchor='lm',latin=False):
    g.text((x,y),s,font=font(size,weight,latin),fill=color,anchor=anchor)


def number(g,x,y,s,size=34,weight=560,color=WHITE):
    # Tabular numerals keep the decimal point and units stationary in motion.
    face=font(size,weight,True)
    width=face.getlength('0')
    for ch in reversed(s):
        advance=width if ch.isdigit() else face.getlength(ch)
        g.text((round(x-advance/2),y),ch,font=face,fill=color,anchor='mm')
        x-=advance


@lru_cache(None)
def badge(kind,source,name):
    scale=3
    w,h=167+len(name)*25,52
    label=Image.new('RGBA',(w*scale,h*scale))
    g=ImageDraw.Draw(label)
    g.rounded_rectangle((0,0,w*scale-1,h*scale-1),radius=h*scale//2,
                        fill=(15,15,15,184),outline=(255,255,255,38),width=2)
    def path(points):
        g.line([((30+x)*scale,(26+y)*scale) for x,y in points],
               fill=WHITE,width=6,joint='curve')
    def circle(x,y,r):
        g.ellipse(tuple(v*scale for v in (30+x-r,26+y-r,30+x+r,26+y+r)), outline=WHITE,width=6)
    if kind=='camera':
        path([(-10,-7),(-6,-7),(-4,-10),(4,-10),(6,-7),(10,-7),(12,-5),(12,7),
              (10,9),(-10,9),(-12,7),(-12,-5),(-10,-7)])
        circle(0,1,5)
    elif kind=='zoom':
        circle(-2,-2,9)
        path([(5,5),(12,12)])
        path([(-6,-2),(2,-2)])
        path([(-2,-6),(-2,2)])
    else:
        path([(0,-12),(11,-6),(11,6),(0,12),(-11,6),(-11,-6),(0,-12)])
        path([(-11,-6),(0,0),(11,-6)])
        path([(0,0),(0,12)])
    text(g,54*scale,25*scale,source,25*scale,600)
    g.line((119*scale,16*scale,119*scale,36*scale),fill=(255,255,255,135),width=3)
    text(g,135*scale,25*scale,name,25*scale,500)
    return label.resize((w,h),Image.Resampling.LANCZOS)


@lru_cache(None)
def corners():
    mask=Image.new('L',(TW*3,TH*3))
    ImageDraw.Draw(mask).rounded_rectangle((0,0,TW*3-1,TH*3-1),radius=66,fill=255)
    return mask.resize((TW,TH), Image.Resampling.LANCZOS)


def base():
    im=Image.new('RGB',(W,H),BG)
    g=ImageDraw.Draw(im)
    text(g,60,54,'K200',51,670,latin=True)
    text(g,211,53,'双臂转箱',40,600)
    g.line((414,36,414,72),fill='#505050',width=2)
    text(g,451,53,'采集轨迹重建',28,400,SUB)
    g.line((2220,39,2220,69),fill='#505050',width=2)
    text(g,2260,53,'帧',26,450,SUB)
    text(g,2500,54,f'/  {N}',29,480,SUB,anchor='rm',latin=True)
    text(g,860,1384,f'{int(N/30//60):02d}:{N/30%60:05.2f}',30,480,SUB,anchor='rm',latin=True)
    g.rounded_rectangle((234,1382,700,1387),radius=3,fill=LINE)
    for x,s in [(907,'箱体转角'),(1315,'右手气阀'),(1700,'右手最大压缩'),(2120,'右手最大侧移')]:
        text(g,x,1384,s,27,440,SUB)
    for x in [1278,1658,2083]:
        g.line((x,1371,x,1399),fill=LINE,width=2)
    for x in (2042,2500):
        text(g,x,1388,'mm',25,480,SUB,'rm',True)
    return im


def tile(frame):
    if frame.shape[:2] != (TH,TW):
        frame=cv2.resize(frame,(TW,TH),interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


def board(a,i,bg,frames):
    pic=bg.copy()
    for j,((x,y,w,h),frm) in enumerate(zip(PLACES,frames,strict=True)):
        img=tile(frm)
        label=badge(*CAPTIONS[j])
        img.paste(label,(20,18),label)
        pic.paste(img,(x,y),corners())
    g=ImageDraw.Draw(pic)
    stage=next(t for end,t in EVENTS if i<end)
    text(g,2182,53,stage,30,550,ORANGE,'rm')
    number(g,2386,54,f'{i+1:04d}',30)
    minutes,seconds=divmod(i/30,60)
    number(g,198,1384,f'{int(minutes):02d}:{seconds:05.2f}',31,560)
    x=round(234+(i+1)/N*466)
    g.rounded_rectangle((234,1382,max(240,x),1387),radius=3,fill=ORANGE)
    g.ellipse((x-6,1378,x+6,1390),fill=ORANGE)
    number(g,1230,1384,f"{max(a['yaw_deg'][i],0.):.1f}°",35)
    opened=a['valves'][i,1]
    status=('开启' if opened else '关闭') if a['valid'][i,1] else '缺测'
    text(g,1616,1383,status,30,600,ORANGE if opened or status=='缺测' else WHITE,'rm')
    axial=a['compression'][i,1].max()*1000
    bend=np.linalg.norm(a['lateral'][i,1],axis=1).max()*1000
    for x,v in [(1982,axial),(2440,bend)]:
        number(g,x,1384,f'{v:.1f}',36,600,ORANGE if v>=.05 else WHITE)
    return pic


def compose(proof=False):
    a=dict(np.load(OUT/'capture.npz'))
    bg=base()
    streams=[cv2.VideoCapture(str(p)) for p in SOURCES]
    for p,s in zip(SOURCES,streams):
        if not s.isOpened() or int(s.get(cv2.CAP_PROP_FRAME_COUNT))!=N or abs(s.get(cv2.CAP_PROP_FPS)-30)>1e-6:
            raise ValueError(f'Expected {N} frames at 30 fps in {p}')
    tmp=MOVIE.with_suffix('.tmp.mp4')
    pipe=None if proof else video(tmp,W,H,30)
    t=time.monotonic()
    sheet=Image.new('RGB',(1536,1728),BG)
    try:
        for i in (KEYS if proof else range(N)):
            frames=[]
            for s in streams:
                if proof:s.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok,frame=s.read()
                if not ok:raise EOFError(i)
                frames.append(frame)
            pic=board(a,i,bg,frames)
            if i in KEYS:
                n=KEYS.index(i)
                sheet.paste(pic.resize((768,432),Image.Resampling.LANCZOS),(n%2*768,n//2*432))
                if i==510:pic.save(OUT/'comparison.jpg',quality=96,subsampling=0)
                if i==741:pic.save(OUT/'preview-24.70s.jpg',quality=96,subsampling=0)
            if pipe:pipe.stdin.write(pic.tobytes())
            if i%200==0:print(i,round(time.monotonic()-t,1),flush=True)
        sheet.save(OUT/'sequence.jpg',quality=95,subsampling=0)
    finally:
        for s in streams:s.release()
        if pipe:
            pipe.stdin.close()
            if pipe.wait():raise RuntimeError('Comparison encoding failed')
    if pipe:tmp.replace(MOVIE)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--proof',action='store_true')
    compose(p.parse_args().proof)
