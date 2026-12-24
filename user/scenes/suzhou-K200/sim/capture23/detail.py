"""Close-ups at 1/3 speed. Source crops have the same pixel bounds as the simulated head."""
import sys
import cv2
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw

from closeup import BLUE, VENT, arrow, blend
from compose import label, BG, TRACK, FG, SUB, GOLD, GREEN
from render import video
from optics import Render
from .model import XML, DEFORM
from .verify import project
from .compare import OUT, SOURCES

# First frame, stop (exclusive), side, close camera, caption, representative sample.
CUTS = [(470, 530, 1, 'cup_R_alt', '右手吸持转向', 510),
        (552, 662, 1, 'cup_R_alt', '关阀后继续贴箱，再撤腕', 605),
        (1057, 1117, 1, 'cup_R', '右手关气侧推', 1082),
        (1340, 1420, 0, 'cup_L', '左手推转与回弹', 1385),
        (1534, 1614, 1, 'cup_R', '右手回推校正', 1570),
        (1700, 1770, 0, 'cup_L', '左手微调后撤离', 1728)]


def render(proof):
    assert DEFORM
    a = dict(np.load(OUT/'capture.npz'))
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    engine = Render(m,2,2,static_cache=False)
    cameras = [cv2.VideoCapture(str(SOURCES[i])) for i in (1,3)]
    out = None if proof else video(OUT/'cups.mp4', 1920, 1080, 30)
    sheet = Image.new('RGB', (1440,1215), BG)
    try:
        for n,(start,stop,side,cam,title,key) in enumerate(CUTS):
            for src in cameras:
                src.set(cv2.CAP_PROP_POS_FRAMES, key if proof else start)
            letter = 'LR'[side]
            flip = cam=='cup_R'
            order = np.arange(14)[::-1] if flip else np.arange(14)
            base = Image.new('RGB',(1920,1080),BG)
            g = ImageDraw.Draw(base)
            label(g,54,53,'K200',40,GREEN,True)
            label(g,214,53,title,39,FG,True)
            label(g,1866,53,f'采集轨迹重建    /    ⅓ 倍速       {n+1:02d}  /  06',28,SUB,True,'rm')
            g.line((54,104,1866,104),fill=TRACK,width=2)
            label(g,54,149,'仿真  ·  吸盘侧面',28,FG,True)
            label(g,54,689,'仿真  ·  头部相机局部',27,GREEN,True)
            label(g,610,689,'实拍  ·  头部相机局部',27,GOLD,True)
            label(g,1210,149,'仿真逐杯读数',29,FG,True)
            label(g,1512,149,'压缩',25,FG,True)
            label(g,1600,149,'侧移与方向',25,BLUE,True)
            label(g,1866,149,'mm',23,SUB,anchor='rm')
            for j,(text,color) in enumerate([('密封',GREEN),('卸压',VENT),('被动接触',GOLD),('无接触',TRACK)]):
                x=1210+j*171
                g.ellipse((x,625,x+17,642),fill=color)
                label(g,x+28,633,text,24,SUB)
            g.line((1210,688,1866,688),fill=TRACK,width=2)
            for i in ([key] if proof else range(start,stop)):
                d.qpos[:]=a['qpos'][i]
                mj.mj_forward(m,d)
                pic=base.copy()
                close=Image.fromarray(engine.frame(d,cam)).crop((0,104,640,374))
                pic.paste(close.resize((1100,464),Image.Resampling.LANCZOS),(54,186))
                u,v=project(d.site('pad_'+letter).xpos)
                u=int(np.clip(round(u),128,512))
                v=int(np.clip(round(v),72,408))
                for j,src in enumerate(cameras):
                    ok,frame=src.read()
                    if not ok:raise EOFError(i)
                    crop=frame[v-72:v+72,u-128:u+128,::-1]
                    pic.paste(Image.fromarray(crop).resize((544,306),Image.Resampling.BICUBIC),(54+j*556,728))
                g=ImageDraw.Draw(pic)
                label(g,1154,149,f'源帧  {i:04d}       {i/30:.2f} s',27,SUB,True,'rm')
                opened=a['valves'][i,side]
                sealed=a['sealed'][i,side]
                passive=~sealed & (a['cup_force'][i,side]>0)
                axial=1000*a['compression'][i,side]
                shear=1000*a['lateral'][i,side]
                bend=np.linalg.norm(shear,axis=-1)
                for row,ids in enumerate((order[:5],order[5:9],order[9:])):
                    for col,j in enumerate(ids):
                        x=1538+round((col-(len(ids)-1)/2)*132)
                        y=250+row*136
                        color=(GREEN if opened else VENT) if sealed[j] else GOLD if passive[j] else TRACK
                        fill=blend(color,.07+.17*max(axial[j]/20,bend[j]/9))
                        g.rounded_rectangle((x-60,y-60,x+60,y+60),radius=16,fill=fill,outline=color,width=3)
                        label(g,x-24,y-32,f'{letter}{j:02d}',20,SUB,True,'mm')
                        arrow(g,x+27,y-32,shear[j,::-1]*([-1,1] if flip else [1,-1]),BLUE)
                        label(g,x,y+2,f'{axial[j]:.2f}',29,FG,True,'mm')
                        label(g,x,y+35,f'{bend[j]:.2f}',26,BLUE,True,'mm')
                valve=('开' if opened else '关') if a['valid'][i,side] else '缺测'
                fields=[('当前气阀',valve),('保持密封',str(sealed.sum())),('被动接触',str(passive.sum())),
                        ('最大压缩',f'{axial.max():.2f} mm'),('最大侧移',f'{bend.max():.2f} mm'),
                        ('箱体转角',f"{a['yaw_deg'][i]:.1f}°")]
                for k,(name,value) in enumerate(fields):
                    x=1210+(k%3)*231
                    y=750+(k//3)*161
                    label(g,x,y,name,25,SUB)
                    label(g,x,y+65,value,37,BLUE if k==4 else FG,True)
                if i==key:
                    sheet.paste(pic.resize((720,405),Image.Resampling.LANCZOS),((n%2)*720,(n//2)*405))
                    if n==1:pic.save(OUT/'cups.jpg',quality=96,subsampling=0)
                if out:out.stdin.write(pic.tobytes()*3)
            print(n+1,title,flush=True)
        sheet.save(OUT/'cup-sequence.jpg',quality=94,subsampling=0)
    finally:
        for src in cameras:src.release()
        if out:
            out.stdin.close()
            assert out.wait()==0

if __name__=='__main__':
    render('--proof' in sys.argv)
