"""Six four-second close-ups of K200 cups. Every frame uses one saved solver state."""
import sys
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageColor
from build import STROKE, LATERAL, SCENE, DT
from compose import label, BG, SUB, FG, TRACK, GOLD, GREEN
from render import video, R
from optics import Render

# Indices are milliseconds. Slow down at seal loss and as the left hand
# lifts so the last 100 ms of recovery are visible. Plot time stays linear.
F = np.arange(100)
CUTS = [
    (4115 + 5*F, 'cup_R_alt', '贴合箱面，逐杯吸附', 69),
    (5900 + 8*F, 'cup_R_alt', '吸持转向', 68),
    (7720 + 10*np.minimum(F,60) + 5*np.clip(F-60,0,26) + 20*np.maximum(F-86,0),
     'cup_R_alt', '关阀卸压，撤腕分离', 68),
    (14380 + 18*F, 'cup_R', '关气侧推', 38),
    (16696 + 32*np.minimum(F,72) + 8*np.maximum(F-72,0), 'cup_L', '箱顶压转，侧弯与回弹', 38),
    (20304 + 10*F, 'cup_R', '箱角接触与摆正', 20),
]
BLUE = '#79d4fe'
VENT = '#c8b0ff'
BASE = '#20343d'


def blend(color, u):
    a,b = map(ImageColor.getrgb, (BASE,color))
    return tuple(round(x*(1-u)+y*u) for x,y in zip(a,b))


def lid_slip(a,m,d,frames):
    """Accumulate in-plane travel of lip centres in the moving carton frame.

    Integrate at the recorded 1 ms cadence, counting an interval only if the
    contact normal force was positive at both ends. Keep this distinct from
    the lateral spring displacement measured in the tool frame.
    """
    ids = [m.body(f'lip_L_{j:02d}').id for j in range(9,14)]
    path = np.zeros((frames[-1]-frames[0]+1,len(ids)))
    for index,i in enumerate(range(frames[0],frames[-1]+1)):
        d.qpos[:] = a['qpos'][i]
        mj.mj_kinematics(m,d)
        box = d.body('carton')
        xy = (d.xpos[ids]-box.xpos) @ box.xmat.reshape(3,3)[:,:2]
        touching = a['cup_force'][i,0,9:] > 0
        if index:
            delta = np.linalg.norm(xy-last_xy,axis=1)*1000
            path[index] = path[index-1]+delta*(touching & last_contact)
        last_xy,last_contact = xy,touching
    return path[frames-frames[0]]


def arrow(draw,x,y,vector,color):
    """Draw the recorded YZ displacement, projected onto the array diagram."""
    length = np.linalg.norm(vector)
    if length < .005:
        draw.ellipse((x-2,y-2,x+2,y+2),fill=TRACK)
        return
    # Keep small deflections legible. The blue number gives the exact norm.
    u = vector/length
    normal = np.array([-u[1],u[0]])
    radius = 8+10*min(length/(1000*LATERAL),1.)
    tip = np.array([x,y])+u*radius
    start = np.array([x,y])-u*radius
    draw.line([tuple(start),tuple(tip-u*5)],fill=color,width=4)
    draw.polygon([tuple(tip),tuple(tip-u*10+normal*6),tuple(tip-u*10-normal*6)],fill=color)


def curves(g,frames,levels,bend,off,release):
    """Draw the two maxima, their separate envelopes and release event markers."""
    label(g,60,725,'14 只吸盘的最大形变',28,FG,True)
    for x,title,col in [(700,'轴向压缩',FG),(894,'侧向位移',BLUE)]:
        g.line((x,725,x+44,725),fill=col,width=4)
        label(g,x+56,725,title,23,col)
    label(g,1134,725,'mm',22,SUB,anchor='rm')
    scale = max(2,int(np.ceil(max(levels.max(),bend.max())/2))*2)
    def xpos(i):
        return np.rint(124+(i-frames[0])*1006/(frames[-1]-frames[0])).astype(int)
    def ypos(v):
        return np.rint(964-v*174/scale).astype(int)
    for h in (0.,scale/2,scale):
        y = ypos(h)
        label(g,99,y,f'{h:g}',23,SUB,anchor='rm')
        g.line((124,y,1130,y),fill=TRACK,width=1)
    xs = xpos(frames)
    for values,col in [(levels,FG),(bend,BLUE)]:
        for curve in values.T:
            g.line(list(zip(xs.tolist(),ypos(curve).tolist())),fill=blend(col,.24),width=1)
    for values,col in [(levels,FG),(bend,BLUE)]:
        g.line(list(zip(xs.tolist(),ypos(values.max(1)).tolist())),fill=col,width=4)
    for t,title in [(off,'关阀'),(release,'解除密封')]:
        if frames[0]<t<frames[-1]:
            x = xpos(t)
            for y in range(785,967,12):
                g.line((x,y,x,y+5),fill=VENT,width=2)
            label(g,x,767,title,19,VENT,anchor='mm')
    for i in [frames[0],frames[-1]]:
        label(g,xpos(i),1010,f'{i/1000:.3f} s',23,SUB,anchor='lm' if i==frames[0] else 'rm')
    return xs,ypos


def scene(a,engine,m,d,k,proof):
    frames,cam,caption,still = CUTS[k]
    side = int(cam!='cup_L')
    flip = cam=='cup_R'
    # Looking along the other plate tangent reverses both axes of the array.
    ids = np.arange(14)[::-1] if flip else np.arange(14)
    levels = 1000*a['compression'][frames,side]
    lateral = 1000*a['lateral'][frames,side]
    vectors = lateral[:,:,[1,0]]*([-1,1] if flip else [1,-1])
    bend = np.linalg.norm(lateral,axis=2)
    valve_off = int(np.flatnonzero(a['valves'][:,1])[-1])+1
    release = int(np.flatnonzero(a['sealed'][:,1].any(axis=1))[-1])+1
    valve_cut = frames[0]<valve_off<frames[-1]
    if valve_cut:
        d.qpos[:] = a['qpos'][valve_off]
        mj.mj_kinematics(m,d)
        wrist0 = float(d.body('suction_R').xpos[0])
        box0 = a['qpos'][valve_off,-7]
    slip = lid_slip(a,m,d,frames) if cam=='cup_L' else None
    base = Image.new('RGB',(1920,1080),BG)
    g = ImageDraw.Draw(base)
    label(g,60,64,'K200',45,GREEN,True)
    label(g,230,64,'吸盘压缩与侧弯',42,FG,True)
    label(g,1860,64,f"{k+1:02d}   /   06       {'左右'[side]}手    ·    {caption}",35,FG,True,'rm')
    g.line((60,120,1860,120),fill=TRACK,width=2)
    label(g,60,169,'近排吸盘与箱面',29,FG,True)
    label(g,1200,169,'逐杯形变',29,FG,True)
    label(g,1460,169,'压缩',24,FG,True)
    label(g,1550,169,'侧移及方向',24,BLUE,True)
    label(g,1860,169,'单位 mm',23,SUB,anchor='rm')
    xs,height = curves(g,frames,levels,bend,valve_off,release)
    label(g,1200,725,'当前读数',28,FG,True)
    g.line((1200,765,1860,765),fill=TRACK,width=1)
    for x,title,col in [(1200,'吸附密封',GREEN),(1372,'关阀卸压',VENT),(1544,'被动接触',GOLD),(1716,'无接触',TRACK)]:
        g.ellipse((x,636,x+16,652),fill=col)
        label(g,x+28,644,title,22,SUB)
    for x,t1,t2 in [(1200,'气阀','最大压缩'),(1428,'密封数量','最大侧移'),(1662,'被动接触','箱体转角')]:
        label(g,x,810,t1,23,SUB)
        label(g,x,937,t2,23,SUB)
    focal = 240/np.tan(.5*np.deg2rad(m.cam(cam).fovy[0]))
    cam_pos = m.cam(cam).pos
    front = [m.body(f"stem_{'LR'[side]}_{j:02d}").pos for j in ids[9:]]
    ticks = [60+round(1074*(.5+(p[2]-cam_pos[2])*focal/640/(p[1]-cam_pos[1]))) for p in front]
    for f in ([still] if proof else range(len(frames))):
        i = frames[f]
        pic = base.copy()
        d.qpos[:] = a['qpos'][i]
        mj.mj_forward(m,d)
        rgb = engine.frame(d,cam)
        crop = Image.fromarray(rgb).crop((0,104,640,374))
        pic.paste(crop.resize((1074,453),Image.Resampling.LANCZOS),(60,210))
        g = ImageDraw.Draw(pic,'RGBA')
        step = frames[f+1]-frames[f] if f+1<len(frames) else frames[f]-frames[f-1]
        label(g,1134,169,f'仿真慢放   {step/40:g}×',25,SUB,anchor='rm')
        label(g,1860,725,f'{i/1000:.3f} s',28,GREEN,True,'rm')
        opened = a['valves'][i,side]
        sealed = a['sealed'][i,side]
        touching = a['cup_force'][i,side]>0
        def state(j):
            if sealed[j]:
                return GREEN if opened else VENT
            return GOLD if touching[j] else TRACK
        for x,j in zip(ticks,ids[9:]):
            g.rounded_rectangle((x-38,228,x+38,265),radius=8,fill='#0f2228dc')
            label(g,x,246,'LR'[side]+f'{j:02d}',21,FG,True,'mm')
            g.line((x,265,x,286),fill=FG,width=2)
        if valve_cut or slip is not None:
            g.rectangle((60,600,1133,662),fill='#0f2228ed')
        if valve_cut:
            if i<valve_off:
                label(g,84,631,f'关阀时刻   {valve_off/1000:.3f} s',24,FG)
            else:
                wrist = (wrist0-d.body('suction_R').xpos[0])*1000
                shift = (a['qpos'][i,-7]-box0)*1000
                phase = '卸压中' if sealed.any() else '被动接触' if touching.any() else '已分离'
                label(g,84,631,phase,25,VENT if sealed.any() else GOLD if touching.any() else FG,True)
                label(g,300,631,f'关阀后撤腕   {max(wrist,0.):.2f} mm',24,FG)
                label(g,1108,631,f'箱心 ΔX   {shift:+.3f} mm',24,FG,anchor='rm')
        if slip is not None:
            label(g,84,631,'沿箱盖累计滑移',23,SUB)
            for x,j in zip([340,620,900],[0,2,4]):
                label(g,x,631,f'L{j+9:02d}   {slip[f,j]:.1f} mm',24,FG,True)
        for row,order in enumerate((ids[:5],ids[5:9],ids[9:])):
            for col,j in enumerate(order):
                x = 1530+(col-(len(order)-1)/2)*132
                y = 275+132*row
                color = state(j)
                load = max(levels[f,j]/(1000*STROKE),bend[f,j]/(1000*LATERAL))
                fill = blend(color,.07+.15*min(1.,load))
                g.rounded_rectangle((x-59,y-59,x+59,y+59),radius=20,fill=fill,outline=color,width=3)
                label(g,x-25,y-32,'LR'[side]+f'{j:02d}',19,SUB,True,'mm')
                arrow(g,x+27,y-32,vectors[f,j],BLUE)
                label(g,x,y+1,f'{levels[f,j]:.2f}',29,FG,True,'mm')
                label(g,x,y+33,f'{bend[f,j]:.2f}',25,BLUE,True,'mm')
        x = xs[f]
        g.line((x,780,x,973),fill=SUB,width=2)
        for values,color in [(levels,FG),(bend,BLUE)]:
            y = height(values[f].max())
            g.ellipse((x-7,y-7,x+7,y+7),fill=color)
        label(g,1200,867,'开启' if opened else '关闭',36,GREEN if opened else FG,True)
        label(g,1428,867,f'{sealed.sum()} / 14',36,FG,True)
        label(g,1662,867,f'{(touching & ~sealed).sum()} / 14',36,FG,True)
        label(g,1200,991,f'{levels[f].max():.2f} mm',35,FG,True)
        label(g,1428,991,f'{bend[f].max():.2f} mm',35,BLUE,True)
        label(g,1662,991,f"{max(a['yaw'][i],0.):.2f}°",35,FG,True)
        yield pic


def main(proof):
    m = mj.MjModel.from_xml_path(str(SCENE))
    d = mj.MjData(m)
    a = dict(np.load(R/'motion.npz'))
    assert m.nskin==28 and DT==.001 and a['qpos'].shape==(24001,m.nq)
    engine = Render(m,samples=2,rays=2)
    out = None if proof else video(R/'cups.mp4',1920,1080)
    still = Image.new('RGB',(1600,1350),BG)
    try:
        for k,cut in enumerate(CUTS):
            for f,pic in enumerate(scene(a,engine,m,d,k,proof)):
                if out:out.stdin.write(pic.tobytes())
                if proof or f==cut[-1]:
                    if k==4:pic.save(R/'cups.jpg',quality=96,subsampling=0)
                    still.paste(pic.resize((800,450),Image.Resampling.LANCZOS),((k%2)*800,k//2*450))
            print('cut',k+1,flush=True)
        still.save(R/'cup-sequence.jpg',quality=95,subsampling=0)
    finally:
        if out:
            out.stdin.close()
            assert out.wait()==0


if __name__=='__main__':main('--proof' in sys.argv)
