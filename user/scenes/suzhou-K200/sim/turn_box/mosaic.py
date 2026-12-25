"""Nine native head views on one clock. Completed trials hold the last frame."""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw

from foundation.runtime import ffmpeg_dir
from fonts import font

SIM = Path(__file__).resolve().parents[1]
FF = ffmpeg_dir(SIM.parent)
TW, TH, FPS, TOP, BAND = 640, 480, 30, 88, 56
W, H = 3*TW, TOP+3*(TH+BAND)
INK, BAR, WHITE, MUTED = '#0c0e11', '#171a1f', '#f4f6fa', '#b2bac6'
LINE, GOLD, PASS, FAIL = '#39414b', '#ffb444', '#6ce0b7', '#ff8f80'


@dataclass(frozen=True)
class Trial:
    path: Path
    frames: int
    seed: int
    yaw: float
    success: bool
    reason: str
    grip: tuple | None = None


def count_frames(path, size):
    info = json.loads(subprocess.check_output([
        str(FF/'ffprobe'), '-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,color_space,avg_frame_rate,duration,pix_fmt:packet=pts_time',
        '-of','json',str(path)]))
    s, = info['streams']
    pts = np.sort([float(r['pts_time']) for r in info['packets']])
    if (not len(pts) or (s['width'],s['height'])!=size or s['avg_frame_rate']!=f'{FPS}/1'
            or s['pix_fmt']!='yuv420p' or s.get('color_space')!='bt709'
            or abs(float(s['duration'])-len(pts)/FPS)>.001):
        raise ValueError(f'Unexpected stream properties in {path}: {s}')
    np.testing.assert_allclose(pts,np.arange(len(pts))/FPS,atol=1e-6,rtol=0,err_msg=str(path))
    return len(pts)


def trial(folder):
    data = json.loads((folder/'summary.json').read_text())
    path = folder/'head.mp4'
    start = data['start']
    yaw = (start['phi']+180*start['flip']+180)%360-180
    if type(data['success']) is not bool or not np.isfinite(yaw):
        raise ValueError(f'Invalid outcome or initial pose in {folder}')
    n = count_frames(path,(TW,TH))
    if abs(float(data['duration_s'])-(n-1)/FPS)>1/FPS+.001:
        raise ValueError(f'Trajectory and video duration differ in {folder}')
    plan=folder/'plan_adaptive.json'
    grip=None
    if plan.is_file():
        values=json.loads(plan.read_text())
        grip=values['offset_mm'],values['dip_deg']
    return Trial(path,n,int(data['seed']),yaw,
                 data['success'],' '.join(str(data.get('reason') or '').split()),grip)


def label(draw, x, y, msg, size, weight=500, color=WHITE, anchor='lm', latin=False):
    draw.text((x,y),msg,anchor=anchor,font=font(size,weight,latin),fill=color)


def clock(tick):
    cs = round(tick*100/FPS)
    return f'{cs//6000:02d}:{cs//100%60:02d}.{cs%100:02d}'


def header(count, length, adaptive=False, previous=None):
    img = Image.new('RGB',(W,TOP),INK)
    g = ImageDraw.Draw(img)
    label(g,26,45,'K200',37,670,latin=True)
    label(g,149,43,'侧吸转箱',32,620)
    g.line((307,27,307,62),fill=LINE,width=2)
    label(g,335,43,'头部主视角',23,500,MUTED)
    if adaptive:
        label(g,475,43,'自适应抓取',20,590,GOLD)
    label(g,1330,44,clock(length),23,500,MUTED,'rm',True)
    g.line((1432,25,1432,63),fill=LINE,width=2)
    if previous is None:
        label(g,1536,43,'批次成功率',22,500,MUTED)
    else:
        label(g,1462,43,'上次',20,500,MUTED)
        label(g,1516,45,f'{previous} / 9',24,540,MUTED,latin=True)
        label(g,1598,44,'→',23,500,MUTED)
        label(g,1646,43,'本次',20,500,MUTED)
    label(g,1766,45,f'{count} / 9',25,540,WHITE,'rm',True)
    label(g,1891,45,f'{count/9:.1%}',30,630,GOLD,'rm',True)
    g.rounded_rectangle((750,42,1193,47),radius=3,fill=LINE)
    return img


def cell(i, item, held):
    img = Image.new('RGB',(TW,BAND),BAR)
    g = ImageDraw.Draw(img)
    g.line((0,0,0,BAND-1),fill=LINE,width=2)
    label(g,22,29,f'{i+1:02d}',24,650,WHITE,latin=True)
    label(g,64,27,'种子',16,480,MUTED)
    label(g,101,29,str(item.seed),18,520,WHITE,latin=True)
    label(g,212,27,'初始偏航',16,480,MUTED)
    label(g,285,29,f'{item.yaw:+.1f}°',19,550,WHITE,latin=True)
    if item.frames==1 and not item.success:
        label(g,394,27,'未启动',16,540,MUTED)
    elif held:
        for x in (397,403):
            g.rectangle((x,22,x+2,34),fill=MUTED)
        label(g,412,27,'定格',16,540,MUTED)
    elif item.grip is not None and item.success:
        offset,dip=item.grip
        label(g,370,27,'偏移',16,480,MUTED)
        label(g,407,29,f'{offset:g} mm',17,540,WHITE,latin=True)
        label(g,493,27,'倾角',16,480,MUTED)
        label(g,530,29,f'{dip:g}°',17,540,WHITE,latin=True)
    color = PASS if item.success else FAIL
    result = '成功' if item.success else '失败'
    if not item.success and item.reason:
        result = item.reason if item.reason.endswith('失败') else result+' · '+item.reason
    max_width = 166 if held or item.frames==1 else 224
    point = 20
    while point>16 and font(point,600).getlength(result)>max_width:
        point -= 1
    if font(point,600).getlength(result)>max_width:
        while font(point,600).getlength(result+'…')>max_width:
            result = result[:-1]
        result += '…'
    label(g,619,27,result,point,600,color,'rm')
    return img


def strips(items, length, previous=None):
    title = header(sum(t.success for t in items),length,any(t.grip for t in items),previous)
    bands = Image.new('RGB',(W,TOP+3*BAND),INK)
    # Draw each caption twice at most. Video padding never changes the verdict.
    for i,t in enumerate(items):
        bands.paste(cell(i,t,False),((i%3)*TW,TOP+(i//3)*BAND))
    for n in range(length):
        bands.paste(title,(0,0))
        g = ImageDraw.Draw(bands)
        for c,x in zip(clock(n),(610,626,639,650,666,677,689,705),strict=True):
            label(g,x,44,c,24,560,WHITE,'mm',True)
        x = round(750+443*n/max(1,length-1))
        g.rectangle((750,42,x,47),fill=GOLD)
        g.ellipse((x-6,38,x+6,50),fill=GOLD)
        for i,t in enumerate(items):
            if n==t.frames:
                bands.paste(cell(i,t,True),((i%3)*TW,TOP+(i//3)*BAND))
        yield bands.tobytes()


def encode(items, path, length, previous=None):
    args = [str(FF/'ffmpeg'),'-v','error','-y','-xerror']
    graph = []
    for i,t in enumerate(items):
        args.extend(['-threads','1','-i',str(t.path)])
        graph.append(f'[{i}:v]tpad=stop_mode=clone:stop={length-t.frames}[c{i}]')
    args.extend(['-f','rawvideo','-s',f'{W}x{TOP+3*BAND}','-pix_fmt','rgb24',
                 '-framerate',str(FPS),'-i','pipe:0'])
    graph.extend([
        '[9:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,split=4[a][b0][b1][b2]',
        f'[a]crop={W}:{TOP}:0:0[top]'])
    for j in range(3):
        graph.append(f'[b{j}]crop={W}:{BAND}:0:{TOP+j*BAND}[bar{j}]')
        graph.append(f'[c{3*j}][c{3*j+1}][c{3*j+2}]hstack=inputs=3:shortest=1[row{j}]')
    graph.append('[top][bar0][row0][bar1][row1][bar2][row2]vstack=inputs=7:shortest=1[out]')
    args.extend(['-filter_complex_threads','2','-filter_complex',';'.join(graph),
                 '-map','[out]','-an','-c:v','libx264','-preset','veryfast','-crf','13',
                 '-threads','5','-g','60','-color_primaries','bt709','-color_trc','bt709',
                 '-colorspace','bt709','-color_range','tv','-movflags','+faststart',
                 '-movie_timescale','90000','-fps_mode','passthrough',str(path)])
    start = monotonic()
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for n,strip in enumerate(strips(items,length,previous)):
            proc.stdin.write(strip)
            if (n+1)%300==0:
                print('Grid',n+1,'/',length,round(monotonic()-start,1),'s',flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Nine-view encoder failed')


@contextmanager
def luma(path):
    args = [str(FF/'ffmpeg'),'-v','error','-xerror','-threads','1','-i',str(path),
            '-an','-filter_threads','1','-vf','extractplanes=y','-pix_fmt','gray',
            '-fps_mode','passthrough','-f','rawvideo','pipe:1']
    with subprocess.Popen(args,stdout=subprocess.PIPE) as proc:
        try:
            yield proc.stdout
            if proc.stdout.read(1) or proc.wait():
                raise ValueError(f'Unexpected frames or decode error in {path}')
        finally:
            if proc.poll() is None:
                proc.terminate()


def read(stream, w, h):
    data = stream.read(w*h)
    if len(data)!=w*h:
        raise EOFError('Short video stream during nine-view verification')
    return np.frombuffer(data,np.uint8).reshape(h,w)


def verify(items, path, length):
    """Compare every tile to the matching decoded source, including all held frames."""
    if count_frames(path,(W,H))!=length:
        raise ValueError('Wrong number of grid frames')
    peak = np.zeros(9)
    with ExitStack() as stack:
        streams = [stack.enter_context(luma(t.path)) for t in items]
        movie = stack.enter_context(luma(path))
        current = [None]*9
        for n in range(length):
            frame = read(movie,W,H)
            for i,t in enumerate(items):
                if n<t.frames:
                    current[i] = read(streams[i],TW,TH)
                x,y = i%3*TW,TOP+BAND+(i//3)*(TH+BAND)
                tile = frame[y:y+TH,x:x+TW]
                error = cv2.norm(tile,current[i],cv2.NORM_L1)/(TW*TH)
                if error>3.:
                    raise ValueError(f'Source mismatch in slot {i+1} at {n}, Y MAE {error:.3f}')
                peak[i] = max(peak[i],error)
    return dict(width=W,height=H,fps=FPS,frames=length,duration_s=length/FPS,
                success_count=sum(t.success for t in items),cells=[
                    dict(slot=i+1,seed=t.seed,success=t.success,reason=t.reason,frames=t.frames,
                         held_frames=length-t.frames,verified_frames=length,peak_luma_mae=float(peak[i]))
                    for i,t in enumerate(items)])


def still(path, tick, dest):
    data = subprocess.check_output([str(FF/'ffmpeg'),'-v','error','-xerror',
             '-ss',f'{tick/FPS:.9f}','-i',str(path),'-frames:v','1','-pix_fmt','rgb24',
             '-f','rawvideo','pipe:1'])
    Image.frombytes('RGB',(W,H),data).save(dest,quality=96,subsampling=0)


def make(folder):
    items = [trial(folder/f'{k:02d}') for k in range(1,10)]
    length = max(t.frames for t in items)
    dest = folder/'K200-nine.mp4'
    temp = dest.with_suffix('.tmp.mp4')
    paired=folder/'paired-check.json'
    previous=None
    if paired.is_file():
        comparison=json.loads(paired.read_text())
        if ([p['seed'] for p in comparison['pairs']]!=[t.seed for t in items]
                or comparison['new_pass']!=sum(t.success for t in items)):
            raise ValueError('Comparison refers to a different batch')
        previous=comparison['old_pass']
    encode(items,temp,length,previous)
    report = verify(items,temp,length)
    temp.replace(dest)
    still(dest,min(length-1,16*FPS),folder/'K200-nine.jpg')
    still(dest,length-1,folder/'final.jpg')
    (folder/'mosaic-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('Verified',length,'frames in all nine cells ·',dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=SIM/'results/batch9')
    make(parser.parse_args().folder)
