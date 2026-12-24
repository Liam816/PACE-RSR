"""Plan-view diagnostic of measured panel positions, in the user's table frame."""
import numpy as np
from PIL import Image, ImageDraw
from fonts import font
from build import SEAM
from tables import DECK_LENGTH, DEPTH, LINE_LENGTH
from turn_box.scene import NEAR
from . import labels
from .mosaic import BOXES


def draw_layout(items, path, *, title='九箱起点与面单位置'):
    from .sequence import footprint
    from turn_box import parcel
    items=list(items)
    height=162+334*((len(items)+2)//3)
    S = 2
    im = Image.new('RGB', (1920*S,height*S), '#f3f6fa')
    draw = ImageDraw.Draw(im)
    ink, gray, coral = '#14253a','#476178','#d94744'
    teal, border = '#008376', '#b2c4d5'
    shades = {'clockwise':'#b9e4cb', 'straight':'#ffe7a1', 'counterclockwise':'#ffcbc6'}

    def text(x, y, value, size=22, weight=500, fill=ink, anchor='lm'):
        draw.text((x*S,y*S),value,font=font(size*S,weight),fill=fill,anchor=anchor)

    def dot(x,y):
        draw.ellipse(((x-8)*S,(y-8)*S,(x+8)*S,(y+8)*S), fill='white',outline='#121e2c',width=4*S)

    text(32,47,'苏州 K200    /    '+title,36,650)
    text(32,101,'左侧钢桌，右侧滚筒。偏角以箱子长边沿输送方向为 0°，逆时针为正。',22,500,gray)
    draw.rounded_rectangle((933*S,29*S,964*S,57*S),radius=6*S,outline=coral,width=3*S)
    text(978,43,'接缝 ±30 cm')
    dot(1192,43)
    text(1213,43,'面单位置')
    draw.line([(1410*S,43*S),(1458*S,43*S)], fill='#97501c',width=5*S)
    text(1471,43,'靠近机器人一面')
    if any(len(trace) for _, trace in items):
        draw.line([(1693*S,43*S),(1739*S,43*S)],fill=teal,width=4*S)
        text(1752,43,'箱心轨迹')
    else:
        text(1693,43,'仅预览初态',22,600,gray)
    text(1887,101,'距离按近侧面中点计算，朝钢桌为正。验收检查整条边的两个端点。',22,500,gray,'rm')
    for k,(row, trace) in enumerate(items):
        i = row['index']
        x0,y0 = 24+630*(k%3), 147+334*(k//3)
        draw.rounded_rectangle((x0*S,y0*S,(x0+610)*S,(y0+316)*S),radius=14*S,fill='#ffffff',
                               outline='#d8e1eb',width=S)
        text(x0+20,y0+31,f"{row.get('slot',i):02d}",23,650,teal)
        name=BOXES[i-1][1] if i<=9 else 'K200 原场景箱'
        text(x0+76,y0+31,name,23,600)
        group = dict(straight='正放',clockwise='顺时针',counterclockwise='逆时针')[row['orientation']]
        text(x0+589,y0+31,group+f"   {row['tilt_deg']:+.1f}°",22,600,ink,'rm')
        scale = 568/(DECK_LENGTH+LINE_LENGTH)
        def xy(p):
            return ((x0+21+scale*(SEAM+DECK_LENGTH-p[1]))*S,
                    (y0+69+scale*(NEAR+DEPTH-p[0]))*S)
        top,bottom=NEAR+DEPTH, NEAR
        left,right=SEAM+DECK_LENGTH,SEAM-LINE_LENGTH
        draw.rectangle([xy((top,left)),xy((bottom,SEAM))],fill='#e7eef7',outline=border,width=2*S)
        draw.rectangle([xy((top,SEAM)),xy((bottom,right))],fill='#eef2f6',outline=border,width=2*S)
        for y in np.arange(SEAM-.038,right,-.089):
            draw.line([xy((top,y)),xy((bottom,y))],fill='#d3dfe9',width=8*S)
        draw.line([xy((top,SEAM)),xy((bottom,SEAM))],fill=ink,width=3*S)
        draw.rounded_rectangle([xy((top+.012,SEAM+.30)),xy((bottom-.012,SEAM-.30))],
                               radius=8*S, outline=coral,width=3*S)
        x,y,a = pose = row['start_xy_yaw']
        corners = [xy(v) for v in footprint(i,pose)]
        draw.polygon(corners,fill=shades[row['orientation']],outline=ink,width=2*S)
        near=corners[1:3] if row.get('grip_face','-X')=='-X' else [corners[0],corners[3]]
        draw.line(near,fill='#97501c',width=5*S)
        if len(trace):
            draw.polygon([xy(v) for v in footprint(i,row['end_xy_yaw'])],outline=teal,width=2*S)
            draw.line([xy(p) for p in trace],fill=teal,width=3*S,joint='curve')
            u,v = xy(trace[-1])
            draw.ellipse((u-5*S,v-5*S,u+5*S,v+5*S),fill=teal)
        # Use the scanned paper's true centre in carton coordinates.
        label = (labels.points(i,row['label_face'])[:4,:2].mean(axis=0) if i<=9 else
                 np.asarray(parcel.label(row['label_face'])['center'])[:2])
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        u, v = xy(label @ [[c,s],[-s,c]] + [x,y])
        dot(u/S,v/S)
        lo,hi=np.asarray(row['front_endpoints_mm'])/10.
        text(x0+20,y0+267,f"近侧面   {row['front_center_mm']/10:+.1f} cm",21,600)
        text(x0+589,y0+267,f"两端   {lo:+.1f} / {hi:+.1f} cm",20,500,gray,'rm')
    im.resize((1920,height),Image.Resampling.LANCZOS).save(path)
