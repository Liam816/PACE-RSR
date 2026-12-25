"""Full-frame K200 head-camera comparison. Source pixels occupy three 640 × 480 tiles."""
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from capture23.compare import EVENTS
from capture23.registration import N
from capture23.source import BASE, SIM
from foundation.runtime import ffmpeg_dir
from fonts import font

ROOT = SIM.parent
FF = ffmpeg_dir(ROOT)
CAPTURE = SIM / 'results/dec23'
OUT = CAPTURE / 'photorealism'
REAL = BASE / 'videos/observation.images.head/chunk-000/file-000.mp4'
SOURCES = (REAL, CAPTURE/'head.mp4', OUT/'head.mp4')
MOVIE = OUT / 'K200-head-three.mp4'
NAMES = ('recording', 'v1.0', 'optimized')
TW, TH, BAR, FPS = 640, 480, 64, 30
W, H = TW * 3, TH + BAR * 2
INK, WHITE, MUTED, LINE, AMBER = '#0b0c0e', '#f6f7f9', '#a9afb8', '#393c42', '#ffae39'


def metadata(path):
    """Check all presentation timestamps in display order, including the last frame."""
    output = subprocess.check_output([
        str(FF/'ffprobe'), '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,duration,nb_frames,pix_fmt,color_space,color_range:packet=pts_time',
        '-of', 'json', str(path)])
    data = json.loads(output)
    info, = data['streams']
    size = (W, H) if path == MOVIE else (TW, TH)
    if (info['width'], info['height']) != size or int(info['nb_frames']) != N or info['avg_frame_rate'] != f'{FPS}/1':
        raise ValueError(f'Expected {size}, {N} frames at {FPS} fps in {path}')
    pts = np.sort(np.array([float(packet['pts_time']) for packet in data['packets']]))
    if len(pts) != N or abs(float(info['duration']) - N/FPS) > 1e-5:
        raise ValueError(f'Incomplete H.264 stream in {path}')
    error = np.max(np.abs(pts - np.arange(N) / FPS))
    if error > 1.e-6:
        raise ValueError(f'Nonuniform presentation clock in {path}')
    info['pts_max_error_seconds'] = float(error)
    return info


def _symbol(kind):
    # Draw the small optical and wireframe icons with subpixel antialiasing.
    s = 4
    image = Image.new('RGBA', (36*s, 36*s))
    pen = ImageDraw.Draw(image)
    def stroke(*pts, ink=WHITE):
        xy = [(round(x*s),round(y*s)) for x,y in pts]
        pen.line(xy, fill=ink, width=2*s, joint='curve')
    if kind == 0:
        stroke((5,10),(10,10),(13,6),(23,6),(26,10),(31,10),(33,12),
               (33,27),(31,29),(5,29),(3,27),(3,12),(5,10))
        pen.ellipse((11.5*s,12*s,24.5*s,25*s),outline=WHITE,width=2*s)
    else:
        stroke((18,3),(31,10.5),(31,25.5),(18,33),(5,25.5),(5,10.5),(18,3))
        stroke((5,10.5),(18,18),(31,10.5))
        stroke((18,18),(18,33))
        if kind == 2:
            pen.polygon([(x*s,y*s) for x,y in ((18,5.6),(27,10.5),(18,15.5),(9,10.5))], fill=AMBER)
    return image.resize((32,32),Image.Resampling.LANCZOS)


def label(g, x, y, value, size=24, weight=500, color=WHITE, anchor='lm', latin=False):
    g.text((x,y), value, fill=color, anchor=anchor, font=font(size, weight, latin))


def number(g, right, value, size=24, weight=540, color=WHITE):
    face=font(size,weight,True)
    for c in reversed(value):
        advance=face.getlength('0' if c.isdigit() else c)
        g.text((round(right-advance/2),BAR+32),c,fill=color,font=face,anchor='mm')
        right-=advance


@lru_cache(None)
def bars():
    strip = Image.new('RGB',(W,BAR*2), INK)
    g = ImageDraw.Draw(strip)
    for col,title in enumerate(('实拍','v1.0 仿真','优化后仿真')):
        center = (col+.5)*TW
        width = font(27,600).getlength(title)
        x = round(center-(44+width)/2) - (68 if col==2 else 0)
        icon = _symbol(col)
        strip.paste(icon,(x,16),icon)
        label(g,x+44,31,title,27,600)
        if col==2:
            label(g,x+width+65,32,'实拍静态背景',19,460,MUTED)
        if col:
            g.line((TW*col,18,TW*col,46),fill=LINE,width=1)
    y=BAR+32
    label(g,28,y,'K200',26,660,latin=True)
    g.line((122,y-12,122,y+12),fill=LINE,width=2)
    label(g,143,y-1,'头部主视角',21,480,MUTED)
    label(g,317,y-1,'帧',20,480,MUTED)
    label(g,438,y,f'/  {N}',22,480,MUTED,latin=True)
    g.rounded_rectangle((702,y-2,1265,y+2),radius=2,fill=LINE)
    number(g,1401,f'{int(N/FPS//60):02d}:{N/FPS%60:05.2f}',23,480,MUTED)
    g.line((1659,y-12,1659,y+12),fill=LINE,width=2)
    label(g,1691,y-1,'箱体转角',20,460,MUTED)
    return strip


def overlay(i,yaw):
    strip=bars().copy()
    g=ImageDraw.Draw(strip)
    y=BAR+32
    stage=next(text for last,text in EVENTS if i<last)
    label(g,1627,y-1,stage,22,600,AMBER,'rm')
    number(g,421,f'{i+1:04d}',23)
    minute,seconds=divmod(i/FPS,60)
    number(g,670,f'{int(minute):02d}:{seconds:05.2f}',24)
    number(g,1892,f'{max(0.,yaw):.1f}°',26,590)
    x=round(702+i/(N-1)*(1265-702))
    if x>703:
        g.rectangle((702,y-2,x,y+2),fill=AMBER)
    g.ellipse((x-5,y-5,x+5,y+5),fill=AMBER)
    return strip


def frame(movie,i):
    """Read a full-resolution frame after accurate seeking, respecting BT.709."""
    data=subprocess.check_output([str(FF/'ffmpeg'),'-v','error','-ss',f'{i/FPS:.8f}',
                                 '-i',str(movie),'-frames:v','1','-pix_fmt','rgb24',
                                 '-f','rawvideo','pipe:1'])
    return Image.frombytes('RGB',(W,H),data)


def contact_sheet(movie):
    """Inspect the same ROI in all columns of the *encoded* film."""
    views=[(510,240,206,'吸持转向','钢板倒影、气管与腕部端盖'),
           (1082,220,172,'侧面接触','封箱胶带、箱底反光与右腕开槽'),
           (1360,44,182,'左臂接力','杯口、纸箱标签与接触阴影')]
    height=360
    spacer=58
    sheet=Image.new('RGB',(W,BAR+len(views)*(spacer+height)),INK)
    sheet.paste(bars().crop((0,0,W,BAR)),(0,0))
    g=ImageDraw.Draw(sheet)
    y=BAR
    for i,x0,y0,stage,detail in views:
        row=frame(movie,i)
        g.line((0,y,W,y),fill=LINE)
        label(g,25,y+28,f'{i/FPS:.2f} s',23,550,AMBER,latin=True)
        label(g,160,y+27,stage,23,580)
        label(g,304,y+28,detail,21,460,MUTED)
        label(g,W-25,y+28,f'第 {i+1} 帧    /    1.6×',20,460,MUTED,'rm')
        y+=spacer
        for j in range(3):
            x=j*TW+x0
            crop=row.crop((x,y0+BAR,x+400,y0+BAR+225))
            sheet.paste(crop.resize((TW,height),Image.Resampling.LANCZOS),(j*TW,y))
        y+=height
    sheet.save(movie.parent/'details.jpg',quality=97,subsampling=0)


def compose(sources=SOURCES, movie=MOVIE, limit=N):
    infos=[metadata(p) for p in sources]
    with np.load(CAPTURE/'capture.npz',allow_pickle=False) as states:
        angles=states['yaw_deg']
        np.testing.assert_allclose(states['time'],np.arange(N)/FPS,rtol=0,atol=1e-6)
    if len(sources)!=3 or not 0<limit<=N:
        raise ValueError('Expected three sources and a valid number of frames')
    movie.parent.mkdir(exist_ok=True,parents=True)
    tmp=movie.with_suffix('.tmp.mp4')
    args=[str(FF/'ffmpeg'),'-v','error','-y']
    filters=[]
    for j,(source,info) in enumerate(zip(sources,infos,strict=True)):
        args.extend(['-threads','2','-i',str(source)])
        # The untagged 480p recording is decoded as limited BT.601. Keep the
        # tagged render paths in BT.709, without resizing or an RGB roundtrip.
        matrix=info.get('color_space','smpte170m' if j==0 else 'bt709')
        rng=info.get('color_range','tv')
        transform='null'
        if matrix!='bt709' or rng!='tv':
            transform=(f'colorspace=iall=bt709:ispace={matrix}:irange={rng}:'
                       'all=bt709:range=tv:fast=1')
        filters.append(f'[{j}:v]{transform},format=yuv420p[c{j}]')
    filters += [
        '[3:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,split=2[t][b]',
        f'[t]crop={W}:{BAR}:0:0[top]',
        f'[b]crop={W}:{BAR}:0:{BAR}[bottom]',
        '[c0][c1][c2]hstack=inputs=3:shortest=1[row]',
        '[top][row][bottom]vstack=inputs=3:shortest=1[out]']
    args.extend(['-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{2*BAR}','-framerate',str(FPS),
                 '-i','pipe:0','-filter_complex_threads','2','-filter_complex',';'.join(filters),
                 '-map','[out]','-an','-c:v','libx264','-threads','4','-crf','11','-preset','fast',
                 '-g','60','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
                 '-color_range','tv','-movflags','+faststart','-movie_timescale','90000',
                 '-fps_mode','passthrough',str(tmp)])
    start=time.monotonic()
    with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        for i in range(limit):
            encoder.stdin.write(overlay(i,angles[i]).tobytes())
            if i%300==0:
                print('Three views', i, round(time.monotonic()-start,1), flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Three-view video encoding failed')
    tmp.replace(movie)
    if limit>510:
        frame(movie,510).save(movie.parent/'comparison.jpg',quality=97,subsampling=0)
    if limit==N:
        contact_sheet(movie)
    print('Encoded',limit,'frames in',round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    compose()
