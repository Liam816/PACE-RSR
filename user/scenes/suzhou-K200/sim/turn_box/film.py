"""Render one solved turn-box trajectory with six synchronized simulated views.

Use python -m turn_box.film --proof for stills. For a quick movie, use
--fps 10 --samples 1 --rays 1. All camera cuts use the recorded event ticks.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import time

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from build import DT
# The shared layout primitives resolve fonts via fonts.py.
from capture23.compare import W, H, TW, TH, BG, WHITE, SUB, LINE, ORANGE, badge, corners, number, text
from motion import smooth
from onboard import lens, MODELS, pose
from optics import Render
from render import video
from studio import Studio, ptr, float32
from .scene import OUT, XML
from .vision import LABELS, bounds, quad

CAPTIONS = [('camera','相机','头部高清'),('zoom','头部','局部放大'),('cube','仿真','第三人称'),
            ('camera','相机','前鱼眼'),('cube','仿真','顶部俯视'),('zoom','特写','右手吸盘')]


def clock(t):
    return f'{int(t//60):02d}:{t%60:05.2f}'


def base(duration,n):
    im=Image.new('RGB',(W,H),BG)
    g=ImageDraw.Draw(im)
    text(g,60,54,'K200',51,670,latin=True)
    text(g,211,53,'吸附转箱',40,600)
    g.line((414,36,414,72),fill='#505050',width=2)
    text(g,451,53,'仿真轨迹',28,400,SUB)
    text(g,1008,53,'右腕 J5',27,450,SUB)
    text(g,1340,53,'密封吸盘',27,450,SUB)
    text(g,1594,54,'/  14',29,480,SUB,anchor='rm',latin=True)
    for x in [1300,1640,2180]:
        g.line((x,39,x,69),fill='#505050',width=2)
    text(g,2220,53,'帧',26,450,SUB)
    text(g,2500,54,f'/  {n}',29,480,SUB,anchor='rm',latin=True)
    text(g,838,1384,clock(duration),30,480,SUB,anchor='rm',latin=True)
    g.rounded_rectangle((234,1382,678,1387),radius=3,fill=LINE)
    for x,s in [(895,'箱心水平偏差'),(1350,'右手气阀'),(1700,'右手最大压缩'),(2120,'右手最大侧移')]:
        text(g,x,1384,s,27,440,SUB)
    for x in [1306,1658,2083]:
        g.line((x,1371,x,1399),fill=LINE,width=2)
    for x,u in [(1265,'px'),(2042,'mm'),(2500,'mm')]:
        text(g,x,1388,u,25,480,SUB,'rm',True)
    return im


def trace(s,d,camera,focal,spp,rays,slot=-1,directions=None):
    s.update(d)
    rgb=np.empty((TH,TW,3),np.uint8)
    s.lib.paintRays(s.scene,TW,TH,ptr(camera),focal,spp,rays,ptr(s.poses),ptr(rgb),
                    ptr(directions),slot)
    return cv2.bilateralFilter(rgb,5,23,1.35)


def flip_view(s,d,spp):
    # Watch along the J5 axis from underneath the forearm. The camera does
    # not rotate with the plate, so the initial half turn is clearly visible.
    wrist=d.joint('Joint5_R')
    target=wrist.xanchor+.245*wrist.xaxis+[0,0,.01]
    eye=target+[-.28,-.065,-.27]
    forward=target-eye
    dist=np.linalg.norm(forward)
    forward/=dist
    right=np.cross(forward,[0,0,1])
    right/=np.linalg.norm(right)
    camera=float32([eye,right,np.cross(forward,right),forward])
    return trace(s,d,camera,TW*dist/.48,spp,1,slot=-2)


def ramp(i,start,stop):
    return smooth((i-start)/max(1,stop-start))


def peel_view(s, d, i, events, spp):
    # Oblique view from robot right. Keep world up and the orientation at
    # valve-off so peeling is counterclockwise and the plate cannot hide it.
    basis = events.release_basis
    k = ramp(i, events.off + 350, events.peel_end)
    retreat = ramp(i, events.peel_end, events.reorient-1000)
    center = d.site("pad_R").xpos + basis @ np.array([-.021, -.040, .062*(1-retreat)])
    a = np.radians(117.)
    forward = basis @ np.array([0., np.sin(a), -np.cos(a)])
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    dist = .175 + k*.060 + retreat*.120
    eye = center - dist*forward
    camera = float32([eye, right, np.cross(forward, right), forward])
    return trace(s, d, camera, TW*dist/(.198+.084*k+.175*retreat), spp, 1, slot=-2)


def wrist(s, d, i, events, spp):
    if i < events.approach or events.reorient <= i < events.push:
        return flip_view(s, d, spp)
    if events.off <= i < events.reorient:
        return peel_view(s, d, i, events, spp)
    # Follow the plate and hold the framing through contact. Pick the side
    # stroke's loaded end from the actual peak compression of the outer row.
    if i < events.off:
        ready = np.array([-82, -40, 30, 225, 293, .07])
        detail = np.array([-97, -40, 86, 118, 123, .01])
        close = ramp(i, events.approach, events.seal[0]-350)
    else:
        ready = np.array([82, 40, 30, 225, 293, .07])
        detail = np.array([97, 40, events.push_focus, 121, 127, .003])
        close = ramp(i, events.push, events.push_contact-250)
        close *= 1-ramp(i, events.push_release+100, events.returned)
    az,y,z,dist,width,tilt = ready + close*(detail-ready)
    plate=d.body('suction_R').xmat.reshape(3,3)
    origin=d.site('pad_R').xpos
    angle=np.radians(az)
    direction=np.array([tilt,np.sin(angle),np.cos(angle)])
    eye=(np.array([-21,y,z])+dist*direction)/1000
    forward=-direction/np.linalg.norm(direction)
    right=np.cross([1.,0,0],forward)
    right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    camera=float32([origin+plate@eye,plate@right,plate@down,plate@forward])
    return trace(s,d,camera,TW*dist/width,spp,1,slot=-2)


@lru_cache(maxsize=1)
def grid(samples):
    y,x=np.ogrid[:TH,:TW]
    j=(np.arange(samples)+.5)/samples
    return (float32((x.flatten()[:,None]+j)/TW-.5),
            float32(((y.flatten()[:,None]+(j*5)%1)/TH-.5)*TH/TW))


def head_detail(s,d,i,events,box,label,samples,rays):
    # Upper-middle tile only. Re-sample the original Brown-Conrady rays at
    # subpixel locations, with the crop clamped to the camera's actual FOV.
    corners=quad(d,label)
    visible=np.clip(box,[0,0],[639,479])
    crop=visible.mean(0)+[0.,8.]
    close=ramp(i,events.lock-850,events.lock+450)
    close*=1-ramp(i,events.lock+600,events.lock+2500)
    progress=(i-events.pull)/(events.lock-events.pull)
    width=203+63*smooth((progress+.08)/.37)-40*smooth((progress-.42)/.36)
    width+=(115-width)*close
    center=crop*(1-close)+(corners.mean(0)+[10,0])*close
    span=width*np.array([.5,.375])
    center=np.clip(center,span-.5,[639.5,479.5]-span)
    gx,gy=grid(samples)
    u=center[0]+gx*width
    v=center[1]+gy*width
    # Bilinear lookup on the original unit-vector field avoids per-frame
    # distortion inversion at 800 x 600. Use true subpixel jitter per sample.
    dirs=cv2.remap(head_rays(),
                   float32(np.broadcast_to(u,(TH,TW,samples))).reshape(TH,-1),
                   float32(np.broadcast_to(v[:,None,:],(TH,TW,samples))).reshape(TH,-1),
                   cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    T=pose(d,'head')
    camera=float32(np.column_stack((T[:3,3],T[:3,:3])).T)
    rgb=trace(s,d,camera,.055,samples,rays,directions=dirs)
    if i>=events.lock:
        points=(corners-center)*TW/width+[(TW-1)/2,(TH-1)/2]
        # Small corner marks avoid covering the printed content.
        points=points.mean(0)+1.08*(points-points.mean(0))
        for p,q,r in zip(points,np.roll(points,-1,0),np.roll(points,1,0)):
            def endpoint(a):
                return p+(a-p)*min(.24,27/np.linalg.norm(a-p))
            path=np.rint([endpoint(q),p,endpoint(r)]).astype(np.int32)
            cv2.polylines(rgb,[path],False,(87,50,5),6,cv2.LINE_AA)
            cv2.polylines(rgb,[path],False,(255,159,10),4,cv2.LINE_AA)
    return rgb


@lru_cache(maxsize=1)
def head_rays():
    return lens(MODELS['head'],1)[:,:,0]


class Board:
    def __init__(self, a, m, n, samples, rays):
        self.a = a
        self.m = m
        self.d = mj.MjData(m)
        self.render = Render(m, samples, rays)
        self.macro = Studio(m, environment_blur=2., wrist=True)
        self.turn_end = int(a["turn_end_i"])
        self.approach = int(a["approach_i"])
        self.pull = int(a["pull_i"])
        self.lock = int(a["lock_i"])
        self.off = int(a["off_i"])
        self.peel_end = int(a["peel_end_i"])
        self.reorient = int(a["reorient_i"])
        self.flip_end = int(a["flip_back_end_i"])
        self.push = int(a["push_i"])
        self.returned = int(a["return_i"])
        self.label = next(t for t in LABELS if t["code"] == str(a["label_code"]))
        self.n = n
        self.background = base(a["time"][-1], n)
        self.seal = np.flatnonzero(a["sealed"][:, 1].any(axis=1))
        j5 = a["qpos"][:, m.joint("Joint5_R").qposadr[0]]
        self.turn_start = np.flatnonzero(abs(j5-j5[0]) > np.radians(.01))[0]
        contacts = self.push + np.flatnonzero(a["hit"][self.push:, 1] > 0)
        if not len(self.seal) or not len(contacts):
            raise ValueError("Expected a right-hand seal and a separate side stroke")
        self.push_contact, self.push_release = contacts[0], contacts[-1]
        if not (0 < self.turn_end <= self.approach <= self.seal[0] <= self.pull < self.off
                < self.peel_end <= self.reorient < self.flip_end <= self.push
                <= self.push_contact <= self.push_release <= self.returned < len(a["time"])):
            raise ValueError("Unexpected turn-box event order")
        self.d.qpos[:] = a["qpos"][self.off]
        mj.mj_forward(m, self.d)
        self.release_basis = self.d.body("suction_R").xmat.copy().reshape(3, 3)
        outer = a["compression"][self.push:, 1, :5]
        self.push_peak = self.push + int(np.argmax(outer.max(axis=1)))
        cup = int(outer.max(axis=0).argmax())
        z = m.body(f"stem_R_{cup:02d}").pos[2] - m.site("pad_R").pos[2]
        self.push_focus = float(np.clip(z*1000, -100, 100))

    def stage(self, i):
        if i < self.turn_start: return "双臂复位"
        if i < self.turn_end: return "右腕 J5 单轴逆时针翻转"
        if i < self.approach: return "翻腕完成 · 稳定等待"
        if i < self.seal[0]: return "开阀贴合" if self.a["valves"][i, 1] else "右手下探"
        if i < self.pull: return "右手吸住箱侧"
        if i < self.off:
            return "标签面朝向相机 · 停转" if i >= self.lock else "吸持拖箱转向"
        if i < self.peel_end: return "关阀 · 右手逆时针剥离"
        if i < self.reorient: return "右臂抬起回撤"
        if i < self.flip_end: return "右腕 J5 单轴顺时针翻转"
        if i < self.push: return "翻腕完成 · 稳定等待"
        if i < self.push_contact: return "右手接近箱侧"
        if i <= self.push_release: return "右手关阀 · 侧拨校正"
        if i < self.returned: return "右臂回撤"
        return "拨正完成 · 双臂复位"

    def frame(self,i,j):
        d,a,r=self.d,self.a,self.render
        d.qpos[:]=a['qpos'][i]
        mj.mj_forward(self.m,d)
        box=bounds(d)
        frames=[r.frame(d,'head'),
                head_detail(r._studio,d,i,self,box,self.label,r.samples,r.rays),
                r.frame(d,'overview'),r.frame(d,'front_fisheye'),r.frame(d,'top'),
                wrist(self.macro,d,i,self,r.samples)]
        pic=self.background.copy()
        for k,img in enumerate(frames):
            if img.shape[:2]!=(TH,TW):
                img=cv2.resize(img,(TW,TH),interpolation=cv2.INTER_CUBIC)
            tile=Image.fromarray(img)
            tag=badge(*CAPTIONS[k])
            tile.paste(tag,(20,18),tag)
            pic.paste(tile,(60+820*(k%3),110+620*(k//3)),corners())
        g=ImageDraw.Draw(pic)
        angle=np.rad2deg(d.joint('Joint5_R').qpos[0])
        count=int(a['sealed'][i,1].sum())
        turning = self.turn_start <= i < self.turn_end or self.reorient <= i < self.flip_end
        number(g,1262,54,f'{angle:+.1f}°',32,560,ORANGE if turning else WHITE)
        number(g,1518,54,str(count),32,560,ORANGE if count else WHITE)
        text(g,2140,53,self.stage(i),30,550,ORANGE,'rm')
        number(g,2360,54,f'{j+1:0{len(str(self.n))}d}',30)
        number(g,198,1384,clock(a['time'][i]),31,560)
        x=round(234+(j+1)/self.n*444)
        g.rounded_rectangle((234,1382,max(240,x),1387),radius=3,fill=ORANGE)
        g.ellipse((x-6,1378,x+6,1390),fill=ORANGE)
        error=abs(box[:,0].mean()-319.5)
        number(g,1222,1384,f'{error:.1f}',35,560,ORANGE if error<2 else WHITE)
        opened=a['valves'][i,1]
        text(g,1616,1383,'开启' if opened else '关闭',30,600,ORANGE if opened else WHITE,'rm')
        axial=a['compression'][i,1].max()*1000
        bend=np.linalg.norm(a['lateral'][i,1],axis=1).max()*1000
        for x,v in [(1982,axial),(2440,bend)]:
            number(g,x,1384,f'{max(v,0):.1f}',36,600,ORANGE if v>=.05 else WHITE)
        return pic


def compose(args):
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(args.trajectory) as src:
        a={k:src[k] for k in ('qpos','time','lock_i','push_i','off_i','peel_end_i','flip_back_end_i','turn_end_i',
                               'approach_i','pull_i','reorient_i','return_i',
                               'label_code','compression','lateral','valves','sealed','hit')}
    model=mj.MjModel.from_xml_path(str(args.scene))
    # Include the elevated mast in the external shot. Neither onboard sensor
    # is reframed, and their native rays are the ones used for evaluation.
    model.cam('overview').fovy[0]=51.
    assert a['qpos'].shape==(len(a['time']),model.nq)
    assert np.allclose(np.diff(a['time']),DT)
    n=round(a['time'][-1]*args.fps)
    # Read the last completed solver step for each video frame.
    times=np.arange(n)*round(1/DT)//args.fps
    board=Board(a,model,n,args.samples,args.rays)
    points = [
        ("start", 0), ("flip", board.turn_end//2), ("ready", board.turn_end),
        ("grip", (board.seal[0]+board.pull)//2), ("turn", (board.pull+board.off)//2),
        ("lock", board.lock+35), ("peel", (board.off+board.seal[-1])//2),
        ("release", (board.peel_end+board.seal[-1])//2),
        ("reverse", (board.reorient+board.flip_end)//2), ("push", board.push_peak),
        ("withdraw", board.push_release+175), ("finish", times[-1]),
    ]
    keys = {int(np.abs(times-i).argmin()): name for name, i in sorted(points, key=lambda p: p[1])}
    movie=args.out/'K200-rollout.mp4'
    tmp=movie.with_suffix('.tmp.mp4')
    proc=None if args.proof else video(tmp,W,H,args.fps)
    sheet=Image.new('RGB',(1536,432*((len(keys)+1)//2)),BG)
    t=time.monotonic()
    try:
        for j in keys if args.proof else range(n):
            pic=board.frame(times[j],j)
            if j in keys:
                pic.save(args.out/(keys[j]+'.jpg'),quality=96,subsampling=0)
                z=list(keys).index(j)
                sheet.paste(pic.resize((768,432),Image.Resampling.LANCZOS),(z%2*768,z//2*432))
            if proc:proc.stdin.write(pic.tobytes())
            if j%50==0 or args.proof:
                print(f'frame {j+1}/{n}, {time.monotonic()-t:.1f} s',flush=True)
        sheet.save(args.out/'sequence.jpg',quality=95,subsampling=0)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():raise RuntimeError('Rollout encoding failed')
    if proc:tmp.replace(movie)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,default=XML)
    p.add_argument('--trajectory',type=Path,default=OUT/'trajectory.npz')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--samples',type=int,choices=(1,2,4),default=2)
    p.add_argument('--rays',type=int,default=2)
    p.add_argument('--fps',type=int,choices=(10,25,30),default=30)
    p.add_argument('--proof',action='store_true')
    compose(p.parse_args())
