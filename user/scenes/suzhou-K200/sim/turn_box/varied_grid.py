"""Compose 4 or 9 side-suction trials on one clock, retaining the 640×480 views."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .mosaic import (BAR, FAIL, FF, FPS, GOLD, INK, LINE, MUTED, PASS, TH, TW,
                     WHITE, clock, count_frames, label, luma, read)

TOP, BAND = 102, 64


@dataclass(frozen=True)
class Readings:
    ticks: np.ndarray
    turn: np.ndarray
    seals: np.ndarray
    current_mm: np.ndarray
    minimum_mm: float
    closest_tick: int
    events: dict
    held: np.ndarray

    def stage(self, n):
        if self.held[n]:
            return '定格'
        for key,name in (('turn_end_i','翻腕'),('on_i','接近'),('pull_i','吸附'),
                         ('off_i','抽离转箱'),('peel_end_i','卸压'),('push_i','回撤'),
                         ('corner_i','左手侧拨'),('relay_i','左手换面'),
                         ('repush_i','右手送回'),('recorner_i','左手侧拨'),
                         ('square_i','左手换面'),
                         ('lock_i','右手居中'),('return_i','回位')):
            if key in self.events and self.ticks[n] < self.events[key]:
                return name
        return '结束'


def readings(folder, record, frames, timeline):
    margin_file = folder/'table_margins.npz'
    if not margin_file.exists() and timeline is None:
        return None
    source_count = max(1,round(record['duration_s']*FPS))
    indices = np.arange(frames) if timeline is None else np.asarray(timeline)
    if len(indices) != frames or (timeline is None and frames != source_count):
        raise ValueError(f'Unexpected frame count in {folder}')
    held = indices >= source_count
    indices = np.minimum(indices, source_count-1)
    ticks = indices*round(1/record['dt'])//FPS
    if timeline is not None:
        meta = folder/'preview-video.json'
        if meta.exists() or margin_file.exists():
            saved = json.loads(meta.read_text())
            if (saved['fps'] != FPS or not np.array_equal(saved['indices'], indices)
                    or not np.array_equal(saved['ticks'], ticks)):
                raise ValueError(f'Preview timing mismatch in {folder}. Render again without --grid-only.')
    if not margin_file.exists():
        return None
    with np.load(margin_file, allow_pickle=False) as data:
        margins = data['margins_m']
    with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
        yaw, sealed, time = data['yaw'], data['sealed'], data['time']
    if (margins.shape != (len(time),4) or not np.isfinite(margins).all()
            or yaw.shape != time.shape or sealed.shape != (len(time),2,14)
            or not np.isfinite(yaw).all() or ticks[-1] >= len(time)
            or not np.allclose(time[ticks],ticks*record['dt'],rtol=0,atol=1e-6)):
        raise ValueError(f'Inconsistent margin or trajectory data in {folder}')
    # Use all four edges at every physics tick, including between displayed frames.
    closest = 1000.*margins.min(axis=1)
    critical = int(closest.argmin())
    return Readings(ticks, yaw[ticks]-yaw[0], sealed[ticks].sum(axis=(1,2)),
                    closest[ticks],float(closest[critical]),critical,record.get('events',{}),held)


@dataclass(frozen=True)
class Take:
    path: Path
    frames: int
    seed: int
    start: tuple
    cups: int
    j5_delta: float
    rotation: float
    success: bool
    trace: Readings | None = None
    grip: str = ''
    label: str = ''
    route: str = ''


def load(folder,preview=False,timeline=None):
    record = json.loads((folder/'summary.json').read_text())
    s = record['start']
    start = (s['x'], s['y'], (s['phi'] + 180*s.get('flip',0)) % 360)
    angles = record['j5_delta'], record['rotation']
    if (not np.isfinite((*start,*angles)).all() or type(record['success']) is not bool
            or type(record['cups']) is not int or not 0 <= record['cups'] <= 14):
        raise ValueError(f'Invalid trial metadata in {folder}')
    path = folder/('preview-head.mp4' if preview else 'head.mp4')
    frames = count_frames(path,(TW,TH))
    trace = readings(folder,record,frames,timeline)
    return Take(path,frames,record['seed'],start,record['cups'],*angles,record['success'],trace,
                record.get('grip_face',''),record.get('label_face',''),record.get('route',''))


def title(items, width, length, same, live=False):
    img = Image.new('RGB', (width,TOP), INK)
    g = ImageDraw.Draw(img)
    label(g, 22, 32, 'K200', 32, 680, latin=True)
    label(g, 130, 30, '侧吸转箱', 28, 620)
    label(g, 264, 31, '头部主视角', 20, 490, MUTED)
    pose = '相同初始位姿' if same else '不同初始位姿'
    label(g, 22, 73, f'同一纸箱   /   15 kg   /   {pose}', 19, 500, MUTED)
    label(g, width-354, 33, clock(length), 22, 520, MUTED, 'rm', True)
    legend = ('转角相对初始位姿    /    桌沿余量用 mm 表示，负值表示越界'
              if live else 'J5 角差 = 关阀时角度 − 开阀时角度')
    if live and any(t.route for t in items):
        legend = 'X 为短面，Y 为长面，正负区分两侧    /    桌沿余量以 mm 计'
        if width>=1900:
            legend += '    /    提前完成的画面保留末帧'
    label(g, 408, 73, legend, 18, 500, MUTED)
    g.rounded_rectangle((552,30,width-486,35), radius=3, fill=LINE)
    g.line((width-310,20,width-310,81), fill=LINE, width=2)
    passed = sum(t.success for t in items)
    label(g, width-265, 30, '成功', 18, 500, MUTED)
    label(g, width-266, 70, f'{passed} / {len(items)}', 26, 620, WHITE, 'lm', True)
    label(g, width-24, 52, f'{passed/len(items):.1%}', 37, 660, GOLD, 'rm', True)
    return img


def cell(i, item, held):
    img = Image.new('RGB', (TW,BAND), BAR)
    g = ImageDraw.Draw(img)
    g.line((0,0,0,BAND-1), fill=LINE, width=2)
    label(g, 19, 33, f'{i+1:02d}', 25, 660, GOLD, latin=True)
    label(g, 76, 31, '吸附', 18, 490, MUTED)
    label(g, 121, 33, f'{item.cups}/14', 22, 560, WHITE, 'lm', True)
    label(g, 198, 31, 'J5 角差', 18, 490, MUTED)
    label(g, 268, 33, f'{item.j5_delta:+.1f}°', 21, 560, WHITE, 'lm', True)
    label(g, 363, 31, '转箱', 18, 490, MUTED)
    label(g, 408, 33, f'{item.rotation:+.1f}°', 21, 560, WHITE, 'lm', True)
    if held:
        label(g, 518, 31, '定格', 16, 500, MUTED)
    label(g, TW-19, 31, '成功' if item.success else '失败', 21, 600,
          PASS if item.success else FAIL, 'rm')
    return img


def live_cell(i, item, frame):
    img = Image.new('RGB', (TW,BAND), BAR)
    g = ImageDraw.Draw(img)
    trace = item.trace
    n = min(frame,item.frames-1)
    g.line((0,0,0,BAND-1),fill=LINE,width=2)
    label(g,15,33,f'{i+1:02d}',24,660,GOLD,latin=True)
    margin_tint=FAIL if trace.current_mm[n]<0 else WHITE
    if item.route:
        angle=(item.start[2]+180)%360-180
        panels=((88,'初始角',f'{angle:+.1f}°',WHITE),
                (171,'吸附面',item.grip,GOLD),
                (244,'标签面',item.label,PASS),
                (312,'密封',f'{trace.seals[n]}/14',WHITE),
                (396,'已转',f'{trace.turn[n]:.1f}°',WHITE),
                (490,'当前余量',f'{trace.current_mm[n]:.1f}',margin_tint))
    else:
        panels=((92,'密封',f'{trace.seals[n]}/14',WHITE),
                (182,'转角',f'{trace.turn[n]:+.1f}°',WHITE),
                (286,'当前余量',f'{trace.current_mm[n]:.1f}',margin_tint),
                (391,'全程最小',f'{trace.minimum_mm:.1f}',FAIL if trace.minimum_mm<0 else PASS),
                (491,'J5 角差',f'{item.j5_delta:+.1f}°',WHITE))
    for x,caption,value,tint in panels:
        label(g,x,16,caption,16,490,MUTED,'mm')
        label(g,x,44,value,19 if item.route else 21,580,tint,'mm',True)
    stage = '定格' if frame >= item.frames else trace.stage(n)
    label(g,587,16,stage,16,520,MUTED,'mm')
    label(g,587,44,'成功' if item.success else '失败',20,600,PASS if item.success else FAIL,'mm')
    return img


def strips(items, columns, length, same, timeline=None, full_speed=None):
    width = columns*TW
    live = any(t.trace is not None for t in items)
    header = title(items,width,length,same,live)
    bands = Image.new('RGB', (width,TOP+columns*BAND), INK)
    last_caption = [None]*len(items)
    for n in range(length):
        bands.paste(header,(0,0))
        g = ImageDraw.Draw(bands)
        if timeline is not None:
            g.rectangle((width-484,14,width-320,56),fill=INK)
            speed = f'{full_speed}×  全程' if full_speed else '3×  片段'
            label(g,width-354,33,speed,21,550,GOLD,'rm')
            t=timeline[n]
            stage='吸附与抽离' if t<30*30 else '左手侧拨' if t<49*30 else '左手换面' if t<64*30 else '右手居中'
            if columns==3 and live and not any(t.route for t in items):
                label(g,1020,73,'J5 角差为开阀至关阀的总变化',18,500,MUTED)
            elif columns==3 and not full_speed:
                label(g,1060,72,stage,20,560,GOLD)
        elif live and columns==3:
            label(g,width-530,74,'原速  1×    /    30 fps',19,560,GOLD)
        for c,x in zip(clock(n if timeline is None else timeline[n]),(429,445,457,469,485,496,507,523),strict=True):
            label(g, x, 33, c, 23, 580, WHITE, 'mm', True)
        x = round(552 + (width-1038)*n/max(1,length-1))
        g.rectangle((552,30,x,35), fill=GOLD)
        g.ellipse((x-6,27,x+6,39), fill=GOLD)
        for i,t in enumerate(items):
            if t.trace is not None:
                k=min(n,t.frames-1)
                caption=(t.trace.seals[k], round(t.trace.turn[k],1),round(t.trace.current_mm[k],1),
                         t.trace.stage(k), n>=t.frames)
                if last_caption[i]!=caption:
                    bands.paste(live_cell(i,t,n), (i%columns*TW, TOP+i//columns*BAND))
                    last_caption[i]=caption
            elif n == 0 or n == t.frames:
                bands.paste(cell(i,t,n>0), (i%columns*TW, TOP+i//columns*BAND))
        yield bands.tobytes()


def encode(items, columns, length, same, path, timeline=None, full_speed=None):
    """Stack the original YUV planes. Only the title and captions are RGB."""
    width = columns*TW
    cmd = [str(FF/'ffmpeg'), '-v','error','-y','-xerror']
    graph = []
    for i,t in enumerate(items):
        cmd.extend(['-threads','1','-i',str(t.path)])
        graph.append(f'[{i}:v]tpad=stop_mode=clone:stop={length-t.frames}[c{i}]')
    cmd.extend(['-f','rawvideo','-s',f'{width}x{TOP+columns*BAND}','-pix_fmt','rgb24',
                '-framerate',str(FPS),'-i','pipe:0'])
    bars = ''.join(f'[b{j}]' for j in range(columns))
    graph.append(f'[{len(items)}:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,'
                 f'format=yuv420p,split={columns+1}[header]{bars}')
    graph.append(f'[header]crop={width}:{TOP}:0:0[top]')
    layers = '[top]'
    for j in range(columns):
        graph.append(f'[b{j}]crop={width}:{BAND}:0:{TOP+j*BAND}[bar{j}]')
        tiles = ''.join(f'[c{j*columns+k}]' for k in range(columns))
        graph.append(f'{tiles}hstack=inputs={columns}:shortest=1[row{j}]')
        layers += f'[bar{j}][row{j}]'
    graph.append(f'{layers}vstack=inputs={1+2*columns}:shortest=1[out]')
    cmd.extend(['-filter_complex_threads','2','-filter_complex',';'.join(graph),
                '-map','[out]','-an','-c:v','libx264','-preset','veryfast','-crf','13',
                '-threads','5','-g','60','-color_primaries','bt709','-color_trc','bt709',
                '-colorspace','bt709','-color_range','tv','-movflags','+faststart',
                '-movie_timescale','90000','-fps_mode','passthrough',str(path)])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n,strip in enumerate(strips(items,columns,length,same,timeline,full_speed)):
            proc.stdin.write(strip)
            if (n+1)%300 == 0:
                print('Grid', n+1, '/', length, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Grid encoder failed')


def verify(items, columns, length, path):
    """Check actual timestamps and compare every decoded tile to its source."""
    width, height = columns*TW, TOP+columns*(TH+BAND)
    if count_frames(path,(width,height)) != length:
        raise ValueError('Unexpected grid length')
    peaks = np.zeros(len(items))
    with ExitStack() as stack:
        streams = [stack.enter_context(luma(t.path)) for t in items]
        movie = stack.enter_context(luma(path))
        last = [None]*len(items)
        for n in range(length):
            frame = read(movie,width,height)
            for i,t in enumerate(items):
                if n < t.frames:
                    last[i] = read(streams[i],TW,TH)
                x, y = i%columns*TW, TOP+BAND+i//columns*(TH+BAND)
                error = cv2.norm(frame[y:y+TH,x:x+TW],last[i],cv2.NORM_L1)/(TW*TH)
                if error > 3:
                    raise ValueError(f'Tile mismatch at frame {n}, slot {i+1}, Y MAE {error:.3f}')
                peaks[i] = max(peaks[i], error)
    return dict(width=width,height=height,fps=FPS,frames=length,duration_s=length/FPS,
                success_count=sum(t.success for t in items), cells=[
                    dict(slot=i+1,seed=t.seed,success=t.success,frames=t.frames,
                         held_frames=length-t.frames,verified_frames=length,peak_luma_mae=peaks[i])
                    for i,t in enumerate(items)])


def make(folder, output=None, timeline=None, *, full_speed=None):
    folders = sorted(p for p in folder.glob('[0-9][0-9]') if p.is_dir())
    columns = {4:2, 9:3}.get(len(folders))
    if not columns or folders != [folder/f'{i+1:02d}' for i in range(len(folders))]:
        raise ValueError('Expected trial folders 01 to 04 or 01 to 09')
    items = [load(f,timeline is not None,timeline) for f in folders]
    same = np.allclose([t.start for t in items],items[0].start,rtol=0,atol=1e-8)
    length = max(t.frames for t in items)
    path = output or folder/'grid.mp4'
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp.mp4')
    encode(items,columns,length,same,tmp,timeline,full_speed)
    report = verify(items,columns,length,tmp)
    report['same_start'] = bool(same)
    if timeline is None:
        report.update(speed=1,full_run=True)
    if timeline is not None:
        report.update(source_frame_indices=np.asarray(timeline).tolist(),
                      preview_speed=full_speed or 3, full_run=full_speed is not None)
    for item, cell_data in zip(items,report['cells'],strict=True):
        trace = item.trace
        cell_data.update(start=item.start,grip=item.grip,label=item.label,route=item.route)
        if trace is not None:
            cell_data.update(minimum_margin_mm=trace.minimum_mm, closest_tick=trace.closest_tick,
                             source_ticks=trace.ticks.tolist(),turn_deg=trace.turn.round(4).tolist(),
                             sealed_count=trace.seals.tolist(), margin_mm=trace.current_mm.round(4).tolist(),
                             held_frames=cell_data['held_frames']+int(trace.held.sum()))
    tmp.replace(path)
    path.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified', length, 'frames in', len(items), 'cells ·', path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    make(args.folder,args.output)
