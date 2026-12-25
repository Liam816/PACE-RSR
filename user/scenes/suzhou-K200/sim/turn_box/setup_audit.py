"""Show the measured initial pose, pickup, physical label and face order of a batch."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from build import HALF
from capture23.registration import sensor
from fonts import font
from preferences import final_alignment
from . import parcel, scene
from .batch import save
from .setups import Setup, check_layout
from .task import Start


def series(slot):
    r=json.loads((slot/'summary.json').read_text())
    root=ET.parse(slot/'scene.xml')
    geom=root.find(f".//body[@name='carton']/geom[@name='{parcel.TAG}']")
    if geom is None or geom.get('mesh')!=parcel.TAG:
        raise ValueError(f'Missing label geometry in {slot}')
    mesh=root.find(f".//mesh[@name='{parcel.TAG}']")
    if mesh is None or mesh.get('file')!=parcel._mesh(r['label_face']):
        raise ValueError(f'Unmatched label mesh in {slot}')
    i=r['events']['pull_i']
    with np.load(slot/'trajectory.npz',allow_pickle=False) as saved:
        q=saved['qpos'][:,-7:]
        n=saved['right_normal'][i]
        pad=saved['pads'][i,1,:2]
        seals=int(saved['sealed'][i,1].sum())
    if len(q)!=r['samples'] or not np.allclose(q[0],Start(**r['start']).pose,rtol=0,atol=1e-8):
        raise ValueError(f'Unmatched initial pose in {slot}')
    if r['success'] and 'final_alignment' in r['events']:
        limits = final_alignment(r['events'])
        if not all(limits.accepts(*parcel.alignment_error(q[t], r['label_face']))
                   for t in (r['events']['lock_i'], -1)):
            raise ValueError(f'Invalid carton alignment in {slot}')
    R=Rotation.from_quat(np.roll(q[:,3:],-1,axis=1)).as_matrix()
    names=list(parcel.FACES)
    basis=np.array([parcel.FACES[f][1] for f in names],float)
    grip=names[int((basis@(-R[i].T@n)).argmax())]
    if grip!=r['grip_face'] or grip==r['label_face'] or seals!=r['cups']:
        raise ValueError(f'Unmatched pickup in {slot}')
    # Closest normal, in the horizontal plane. This is an orientation
    # sequence, distinct from the label detector's visibility threshold.
    rays=sensor('head')[0][:2]-q[:,:2]
    scores=np.einsum('ni,nij,kj->nk',rays,R[:,:2],basis)
    side=scores.argmax(1)
    indices=np.r_[0,np.flatnonzero(np.diff(side))+1]
    order=[dict(step=int(k),face=names[side[k]]) for k in indices]
    if r['success'] and order[-1]['face']!=r['label_face']:
        raise ValueError(f'Label not facing camera at finish in {slot}')
    angle=np.degrees(np.arctan2(R[0,1,0],R[0,0,0]))
    return dict(slot=slot.name,seed=r['seed'],route=r['route'],initial_xy_m=q[0,:2],
                initial_deg=angle,grip=grip,label=r['label_face'],seals=seals,
                rotation_deg=r['rotation'],local_pad_m=R[i,:2,:2].T@(pad-q[i,:2]),
                order=order,minimum_margin_mm=r['table']['minimum_margin_mm'])


def diagram(rows,path):
    W,H=1776,268+464*((len(rows)+2)//3)
    im=Image.new('RGB',(2*W,2*H),'#eff3f6')
    pen=ImageDraw.Draw(im)
    ink,muted,teal,amber='#11293c','#51697a','#007861','#cb5800'
    def xy(p):
        return tuple(round(v*2) for v in p)
    def rect(bounds,fill,r=0):
        pen.rounded_rectangle(xy(bounds),radius=2*r,fill=fill)
    def text(x,y,t,size,col=ink,weight=540,anchor='lm',latin=False):
        pen.text(xy((x,y)),t,fill=col,font=font(2*size,weight,latin),anchor=anchor)
    def line(pts,col,width=2):
        pen.line([xy(p) for p in pts],fill=col,width=round(2*width))
    text(36,49,f'K200   /   {len(rows)} 条转箱轨迹',24,muted,620)
    text(34,109,'初始箱姿与实际吸附面',44,ink,670)
    text(710,65,'俯视图    ·    机器人在下方    ·    同一比例与原点',24,muted)
    for x,col,caption in [(711,amber,'吸附面与吸盘板中心'),(1065,teal,'标签及所在面')]:
        line([(x,115),(x+37,115)],col,8)
        text(x+51,115,caption,21,col,600)
    text(1370,115,'X 短面    /    Y 长面',21,muted)
    scale=413.
    for idx,row in enumerate(rows):
        left=36+574*(idx%3 + (3-min(len(rows),3))/2)
        top=166+464*(idx//3)
        rect([left,top,left+556,top+446],'white',18)
        text(left+19,top+33,row['slot'],28,ink,680,latin=True)
        kind={'long':'吸长面','short':'吸短面','opposite':'吸短面 · 对面标签'}[row['route']]
        text(left+70,top+33,kind,21,ink,610)
        text(left+536,top+33,f"初始 {row['initial_deg']:+.1f}°    转动 {row['rotation_deg']:.1f}°",19,muted,540,'rm')
        # Preserve a constant window of the infeed deck across the nine views.
        def project(point):
            x,y=point
            return np.array([left+278-scale*(y+.222),top+361-scale*(x-scene.NEAR)])
        rect([left+18,top+62,left+538,top+361],'#e7edf1',6)
        for y in np.arange(-.82,.4,.05):
            u=project((1.4,y))[0]
            line([(u,top+65),(u,top+357)],'#d3dfe5',1)
        line([(left+18,top+361),(left+538,top+361)],'#8399a9',3)
        a=np.radians(row['initial_deg'])
        R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        def point(local):
            return project(row['initial_xy_m']+R@local)
        corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*HALF[:2]
        pen.polygon([xy(point(c)) for c in corners],fill='#f0d2a9',outline='#966935',width=4)
        line([point([-HALF[0],0]),point([HALF[0],0])],'#c9a676',9)
        for face,col in [(row['label'],teal),(row['grip'],amber)]:
            norm=np.array(parcel.FACES[face][1][:2])
            axis=norm[::-1]
            center=norm*HALF[:2]
            span=axis*HALF[:2]*.98
            line([point(center-span),point(center+span)],col,7)
            if face==row['grip']:
                p=point(center+axis*(axis@row['local_pad_m']))
                pen.ellipse(xy([*list(p-7),*list(p+7)]),fill=col,outline='white',width=3)
            else:
                line([point(center-axis*.0725-norm*.015),point(center+axis*.0725-norm*.015)],col,12)
                line([point(center-axis*.06-norm*.015),point(center+axis*.06-norm*.015)],'white',5)
        x,y=row['initial_xy_m']*1000
        text(left+27,top+86,f'X {x:.0f}   Y {y:.0f}  mm',17,muted,540,latin=True)
        text(left+20,top+387,f"吸附 {row['grip']}   {row['seals']}/14",19,amber,610)
        text(left+534,top+387,'标签 '+row['label'],19,teal,610,'rm')
        text(left+20,top+421,'朝向相机的面',17,muted)
        text(left+155,top+421,'   →   '.join(stage['face'] for stage in row['order']),19,ink,610)
    text(36,H-57,'每个时刻取与头部相机方向水平夹角最小的侧面，连续相同的面仅记一次。',21,muted)
    text(W-36,H-57,'坐标单位 mm    ·    灰线为近桌沿',20,muted,540,'rm')
    im.resize((W,H),Image.Resampling.LANCZOS).save(path)


def audit(root):
    batch = json.loads((root/'batch.json').read_text())
    count = len(batch['trials'])
    if not count or count != batch['total']:
        raise ValueError('Incomplete setup batch')
    slots=[root/f'{i:02}' for i in range(1,count+1)]
    records=[json.loads((slot/'summary.json').read_text()) for slot in slots]
    for offset in range(0, count, 9):
        cases = [(Setup(**r['setup']), Start(**r['start'])) for r in records[offset:offset+9]]
        if any(cfg.variant >= 0 for cfg, _ in cases):
            check_layout(cases)
    rows=[series(slot) for slot in slots]
    save(root/'setups.json',rows)
    # Keep figures to a readable size for quota-based collections.
    for offset in range(0, count, 9):
        name = 'setups.png' if offset == 0 else f'setups-{offset//9+1:02d}.png'
        diagram(rows[offset:offset+9],root/name)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
