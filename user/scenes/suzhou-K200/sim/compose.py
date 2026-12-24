"""Produce two synchronised, time-stamped comparisons and a contact sheet."""
from fonts import font as resolve_font
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw
from render import R, video
from physics import phase
from onboard import MODELS

BG='#101e24'
FG='#f2f6f6'
SUB='#afc3c8'
GREEN='#71e0c5'
TRACK='#40555d'
GOLD='#ffcd7c'
PANEL=900
H=675
FPS=25

def font(size,bold):
    return resolve_font(size,600 if bold else 400)

def label(draw,x,y,value,size=26,col=FG,bold=False,anchor='lm'):
    draw.text((x,y),str(value),font=font(size,bold),fill=col,anchor=anchor)

def read(cap,w=PANEL,h=H,fish=False):
    ok,frame=cap.read()
    if not ok:raise ValueError('Video ended early')
    if fish:
        x,y,r=map(round,MODELS['front_fisheye']['aperture_cx_cy_radius'])
        r+=6
        frame=frame[y-r:y+r,x-r:x+r]
    return Image.fromarray(cv2.resize(frame,(w,h),interpolation=cv2.INTER_CUBIC)[:,:,::-1])

def screen(views,stats):
    pic=Image.new('RGB',(1920,1080),BG)
    g=ImageDraw.Draw(pic)
    label(g,48,52,'K200',42,GREEN,True)
    label(g,192,52,'双臂转箱',40,FG,True)
    label(g,1872,52,f"底盘至桌边  {stats['deck_gap_m']:.3f} m       /       肩高  {stats['shoulder_height_m']:.3f} m       /       MuJoCo    14 轴",26,SUB,anchor='rm')
    g.line((48,99,1872,99),fill=TRACK,width=2)
    for i,(title,sub) in enumerate(views):
        x=48+924*i
        label(g,x,138,title,28,FG,True)
        label(g,x+PANEL,138,sub,23,SUB,anchor='rm')
    g.rounded_rectangle((48,968,1872,975),radius=3,fill=TRACK)
    pushes = sorted(c['first_s'] for c in stats['contacts'] if c['first_s'] > 10.)
    for t,mark in [(0,'翻腕'),(stats['seal_s'],'吸附'),(stats['box_center_crosses_seam_s'],'过缝'),
                   (stats['release_s'],'释放'),(10.62,'换向'),(pushes[0],'右手侧推'),(pushes[1],'左手压转'),(pushes[2],'右手摆正'),(23.5,'回位')]:
        x=round(48+76*t)
        label(g,x,1018,mark,23,SUB,anchor='lm' if not t else 'mm')
        g.line((x,959,x,966),fill=SUB,width=2)
    return pic

def compare(stats,a,onboard=False):
    if onboard:
        names=['head','front_fisheye']
        views=[('头部相机','透视镜头'),('前鱼眼','有效视场约 151°')]
        key='dual-camera'
    else:
        names=['overview','top']
        views=[('整机视角','右侧滚筒架与接料桌'),('桌面俯视','机器人正前方朝上')]
        key='K200'
    bg=screen(views,stats)
    c1,c2=[cv2.VideoCapture(str(R/(n+'.mp4'))) for n in names]
    out=video(R/(key+'.mp4'),1920,1080)
    try:
        for j in range(600):
            t=j/FPS
            i=j*40
            pic=bg.copy()
            pic.paste(read(c1),(48,176))
            if onboard:
                pic.paste('black',(972,176,1872,851))
                pic.paste(read(c2,H,H,True),(1085,176))
            else:pic.paste(read(c2),(972,176))
            g=ImageDraw.Draw(pic)
            label(g,48,907,phase(t),36,GREEN,True)
            label(g,452,907,'气阀',26,SUB)
            vac=bool(a['valves'][i,1])
            label(g,535,907,'开启' if vac else '关闭',30,GOLD if vac else FG,True)
            label(g,772,907,'沿桌位移',26,SUB)
            label(g,906,907,'%+.1f mm'%((a['qpos'][i,-6]-a['qpos'][0,-6])*1000),33,FG,True)
            label(g,1230,907,'累计转角',26,SUB)
            label(g,1364,907,'%.2f°'%max(a['yaw'][i],0),33,FG,True)
            label(g,1872,907,'%.2f s'%t,31,FG,True,'rm')
            x=round(48+1824*j/599)
            g.rounded_rectangle((48,968,max(55,x),975),radius=3,fill=GREEN)
            g.ellipse((x-10,961,x+10,981),fill=FG)
            out.stdin.write(pic.tobytes())
            if j==164:pic.save(R/(key+'.jpg'),quality=95,subsampling=0)
    finally:
        c1.release();c2.release()
        out.stdin.close()
        assert out.wait()==0

def still(a):
    pic=Image.new('RGB',(1920,1100),BG)
    g=ImageDraw.Draw(pic)
    label(g,42,57,'K200   双臂转箱',42,FG,True)
    label(g,1878,57,'滚筒架  /  接料桌      ·      双臂 14 轴      ·      24 s',27,SUB,anchor='rm')
    c=cv2.VideoCapture(str(R/'top.mp4'))
    points=[(4.72,'短端吸附'),(6.60,'横拉过缝'),(8.12,'关阀卸压'),(15.56,'右手侧推'),(18.16,'左手压转'),(22.60,'摆正')]
    for j,(t,mark) in enumerate(points):
        x=42+(j%3)*620
        y=110+(j//3)*484
        c.set(cv2.CAP_PROP_POS_FRAMES,round(t*FPS))
        frm=read(c,640,480).crop((0,10,640,440)).resize((596,400),Image.Resampling.LANCZOS)
        pic.paste(frm,(x,y))
        label(g,x,y+432,f'{t:.2f} s',24,SUB)
        label(g,x+136,y+432,mark,28,FG,True)
        label(g,x+596,y+432,f"{max(0,a['yaw'][round(1000*t)]):.2f}°",28,GREEN,True,'rm')
    c.release()
    pic.save(R/'sequence.jpg',quality=95,subsampling=0)

if __name__=='__main__':
    a=dict(np.load(R/'motion.npz'))
    stats=json.loads((R/'metrics.json').read_text())
    still(a)
    compare(stats,a)
    compare(stats,a,True)
