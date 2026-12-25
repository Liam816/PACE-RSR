"""K200 three-carton, two-camera review. Keep all six sensor images intact."""
from contextlib import ExitStack
from functools import lru_cache
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from rgbd9.mosaic import BOXES
from turn_box.mosaic import FF, FPS, TW, TH, count_frames, label, clock, luma, read
from turn_box.batch import save

W, TOP, BAND = TW*2, 64, 48
H = TOP+3*(TH+BAND)
MINT, INK, SLATE, MUTED = '#79e3cc','#10181e','#1a2932','#b9cbd5'


def action(ev,tick):
    if tick >= ev['return_i']:
        return '双臂已回位'
    if tick >= ev['return_start_i']:
        return '双臂回位'
    if tick >= ev['lock_i']:
        return '面单复核'
    if tick >= ev['push_i']:
        row = next((v for v in reversed(ev.get('feedback', ())) if v['tick']<=tick),None)
        if row:
            stage = {'recovery_i':'反向纠偏' if row['hand']=='L' else '重新接触',
                     'square_i':'居中','relay_i':'接力'}.get(row['stage'],'调整箱位' if
                     ev.get('corner_i') is None else '转箱')
            mode = dict(observe='观察',probe='试探',advance='连续推送',trim='微调',
                        settle='复测',release='撤手',reverse='换手',lost='重定位')[row['mode']]
            return (dict(L='左臂',R='右臂').get(row['hand'],'双臂')+' · '+stage+' / '+mode)
    for key,title in [('reorient_i','右腕复位'),('off_i','关阀与剥离'),('pull_i','吸拖转箱'),
                      ('on_i','侧吸建压'),('approach_i','接近短面'),('turn_end_i','对准短面')]:
        if tick>=ev[key]:
            return title
    return '右腕翻转'


@lru_cache(256)
def caption(name, mass, slot, title):
    im = Image.new('RGB',(W,BAND),SLATE)
    d = ImageDraw.Draw(im)
    label(d,22,24,f'{slot:03d}',22,630,MINT,latin=True)
    label(d,94,23,name,22,600)
    label(d,614,24,f'{mass:.2f} kg',20,540,MUTED,'rm',True)
    label(d,664,23,title,21,560,'#ffcd88' if '纠偏' in title else MINT)
    return im


def strips(rows, lengths):
    base=Image.new('RGB',(W,TOP+BAND*3),INK)
    d=ImageDraw.Draw(base)
    label(d,22,32,'K200',29,660,latin=True)
    label(d,135,31,'头部主相机',24,610)
    label(d,664,31,'前鱼眼相机',24,610)
    label(d,614,32,'HEAD',17,600,MUTED,'rm',True)
    label(d,1256,32,'FISHEYE  01',17,600,MUTED,'rm',True)
    for frame in range(max(lengths)):
        for j,(r,n) in enumerate(zip(rows,lengths,strict=True)):
            title = action(r['events'],frame*1000//FPS) if frame<n else '已完成 · 末帧保持'
            top=TOP+j*BAND
            base.paste(caption(BOXES[r['scan']['index']-1][1],r['mass_kg'],r['slot'],title),(0,top))
            label(d,W-24,top+24,clock(min(frame,n-1)),19,520,MUTED,'rm',True)
            d.rectangle((0,top+BAND-3,round((W-1)*(frame+1)/n),top+BAND-1),fill=MINT)
        yield base.tobytes()


def compose(root,rows):
    paths = [root/f'{j:02d}'/p for j in range(1,4) for p in ('head.mp4','fisheye_1.mp4')]
    counts = [count_frames(p,(TW,TH)) for p in paths]
    lengths = counts[::2]
    if lengths != counts[1::2]:
        raise ValueError('Unpaired camera frames')
    n=max(lengths)
    tmp=root/'grid.tmp.mp4'
    cmd=[str(FF/'ffmpeg'),'-v','error','-xerror','-y']
    graph=[]
    for j,p in enumerate(paths):
        cmd.extend(['-threads','1','-i',str(p)])
        graph.append(f'[{j}:v]tpad=stop_mode=clone:stop={n-counts[j]}[c{j}]')
    cmd += ['-f','rawvideo','-s',f'{W}x{TOP+3*BAND}','-pix_fmt','rgb24',
            '-framerate',str(FPS),'-i','pipe:0']
    graph += ['[6:v]scale=out_range=tv:out_color_matrix=bt709,format=yuv420p,split=4[a][b0][b1][b2]',
              f'[a]crop={W}:{TOP}:0:0[top]']
    for j in range(3):
        graph += [f'[b{j}]crop={W}:{BAND}:0:{TOP+j*BAND}[bar{j}]',
                  f'[c{2*j}][c{2*j+1}]hstack=inputs=2:shortest=1[row{j}]']
    graph.append('[top][bar0][row0][bar1][row1][bar2][row2]vstack=inputs=7:shortest=1[out]')
    cmd += ['-filter_complex_threads','2','-filter_complex',';'.join(graph),'-map','[out]',
            '-an','-c:v','libx264','-threads','5','-crf','14','-preset','veryfast','-g','60',
            '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
            '-movflags','+faststart','-movie_timescale','90000','-fps_mode','passthrough',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for data in strips(rows,lengths):
            encoder.stdin.write(data)
    if encoder.returncode or count_frames(tmp,(W,H))!=n:
        raise ValueError('Review encoding failed')
    peaks=np.zeros(6)
    last=[None]*6
    with ExitStack() as stack:
        streams=[stack.enter_context(luma(p)) for p in paths]
        grid=stack.enter_context(luma(tmp))
        for k in range(n):
            frame=read(grid,W,H)
            for j,stream in enumerate(streams):
                if k<counts[j]:
                    last[j]=read(stream,TW,TH)
                y=TOP+BAND+j//2*(TH+BAND)
                x=j%2*TW
                diff=frame[y:y+TH,x:x+TW].astype('i2')-last[j]
                peaks[j]=max(peaks[j],float(abs(diff).mean()))
    if peaks.max()>4:
        raise ValueError(f'Review source mismatch {peaks}')
    tmp.replace(root/'K200-3x2.mp4')
    save(root/'grid.json',dict(slots=[r['slot'] for r in rows],fps=FPS,frames=n,rows=lengths,
         cameras=['head','fisheye_1'],size=[W,H],max_frame_luma_mae=peaks.tolist()))
