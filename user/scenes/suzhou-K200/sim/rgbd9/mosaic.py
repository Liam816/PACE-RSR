"""Compose and verify nine full-resolution K200 head streams on one clock."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image, ImageDraw

from rollout.review import digits
from turn_box.mosaic import FF, FPS, TH, TW, clock, count_frames, label, luma, read
from . import assets

SIM = Path(__file__).resolve().parents[1]
TOP, BAND = 72, 56
WIDTH, HEIGHT = TW * 3, TOP + 3 * (TH + BAND)
INK, BAR, LINE = '#0d151b', '#18242c', '#374752'
WHITE, MUTED, MINT = '#f6f8fa', '#c0cdd4', '#63dfc1'

# Display names in the delivery order. Keep full names and scan IDs in grid.json.
BOXES = (
    ('3907b63a77', '云南白药'),
    ('46bad4dc37', '盐酸多巴酚丁胺'),
    ('4866679359', '澳诺 · 葡萄糖酸钙锌'),
    ('4ffebc7c01', '华鲁 · 盐酸利多卡因'),
    ('5f6f448eef', '普德 · 银杏达莫'),
    ('68c2091137', '安琪纽特 · 蛋白粉'),
    ('70a3522439', '清花润'),
    ('79a06d1392', '吉林敖东 · 安神补脑液'),
    ('c8a5af8634', '海思科 · 环泊酚'),
)


@dataclass(frozen=True)
class View:
    path: Path
    frames: int
    scan_id: str
    name: str
    short: str
    size_mm: tuple
    events: dict
    face: str = "+Y"
    tilt: float = 0.


def views(folder):
    for number, (scan_id, short) in enumerate(BOXES, start=1):
        box = assets.meta(number)
        path = folder / f'{number:02d}' / 'head.mp4'
        dims = np.asarray(box['half_m']) * 2000
        if box['id'] != scan_id or dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValueError(f'Check scan and dimensions for slot {number}')
        scene = path.with_name('scene.xml')
        if scene.is_file():
            root = ElementTree.parse(scene)
            mesh = root.find("asset/mesh[@name='carton_shell']")
            expected = assets.folder(number).relative_to(SIM) / 'shell.msh'
            if mesh is None or not Path(mesh.get('file', '')).match(str(expected)):
                raise ValueError(f'Unexpected carton mesh in {scene}')
            geom = root.find(".//geom[@name='carton_collision']")
            np.testing.assert_allclose(np.fromstring(geom.get('size'), sep=' '), box['half_m'], atol=1e-7)
        episode = json.loads(path.with_name('summary.json').read_text())
        events = episode['events']
        yield View(path, count_frames(path, (TW, TH)), scan_id, box['name'], short,
                   tuple(dims.tolist()), events, episode.get('label_face','+Y'),
                   episode.get('plan',{}).get('phi',-90.)+90.)


def phase(view, n):
    if n >= view.frames:
        return '定格'
    tick = n * 1000 // FPS
    for key, title in (('return_i','双臂到位'), ('return_start_i','双臂回位'),
                       ('lock_i','面单复核'), ('recovery_i','偏差修正'), ('square_i','观察与居中'),
                       ('recorner_i','左手继续转箱'),
                       ('repush_i','左手继续转箱'), ('relay_i','右手接力'),
                       ('corner_i','左手继续转箱'), ('push_i','左手调整箱位' if view.face=='-X' else '左手转箱'),
                       ('reorient_i','右腕复位'), ('off_i','关阀撤手'),
                       ('pull_i','右手吸拖转箱'), ('on_i','右手侧吸'),
                       ('approach_i','右手接近')):
        if key in view.events and tick >= view.events[key]:
            return title
    return ''


def caption(i, view, stage):
    band = Image.new('RGB', (TW, BAND), BAR)
    g = ImageDraw.Draw(band)
    if i % 3:
        g.line((0, 0, 0, BAND - 1), fill=LINE, width=2)
    label(g, 20, 29, f'{i+1:02d}', 25, 670, MINT, latin=True)
    label(g, 68, 27, view.short, 24, 600, WHITE)
    if stage:
        label(g, TW - 20, 27, stage, 21, 560, '#ffcc7c' if stage=='定格' else MINT, 'rm')
    else:
        size = ' × '.join(f'{mm:.1f}' for mm in view.size_mm)
        label(g, TW - 20, 29, size + ' mm', 20, 500, MUTED, 'rm', True)
    return band


def strips(items, length):
    # Send one strip per frame to FFmpeg. The nine YUV views bypass RGB conversion.
    strip = Image.new('RGB', (WIDTH, TOP + 3 * BAND), INK)
    g = ImageDraw.Draw(strip)
    label(g, 20, 35, '苏州', 28, 600, WHITE)
    label(g, 86, 37, 'K200', 31, 690, WHITE, latin=True)
    g.line((196, 21, 196, 51), fill=LINE, width=2)
    title = '双臂转箱' if all('square_i' in v.events for v in items) else '侧吸转箱'
    label(g, 222, 35, title, 28, 600, WHITE)
    label(g, 365, 35, '头部主相机', 22, 500, MUTED)
    label(g, 1450, 37, f'1×   /   {FPS} fps', 22, 540, MUTED, 'rm', True)
    g.line((1476, 23, 1476, 49), fill=LINE, width=2)
    label(g, 1502, 35, '仿真时间', 21, 500, MUTED)
    label(g, 1900, 37, '/   ' + clock(length), 24, 540, MUTED, 'rm', True)
    stages = [None] * len(items)
    for n in range(length):
        for i, view in enumerate(items):
            stage = phase(view, n)
            if stage != stages[i]:
                strip.paste(caption(i, view, stage), (i % 3 * TW, TOP + i // 3 * BAND))
                stages[i] = stage
        g.rectangle((1590, 0, 1755, TOP - 1), fill=INK)
        digits(g, 1755, 37, clock(n), 29, WHITE)
        x = 520 + round(760 * (n + 1) / length)
        g.rectangle((520, 34, 1280, 37), fill=LINE)
        g.rectangle((520, 34, x, 37), fill=MINT)
        yield strip.tobytes()


def encode(items, length, path):
    args = [str(FF / 'ffmpeg'), '-v', 'error', '-xerror', '-y']
    graph = []
    for i, view in enumerate(items):
        args += ['-threads', '1', '-i', str(view.path)]
        graph.append(f'[{i}:v]tpad=stop_mode=clone:stop={length-view.frames}[c{i}]')
    args += ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{TOP+3*BAND}',
             '-framerate', str(FPS), '-i', 'pipe:0']
    graph += ['[9:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,'
              'format=yuv420p,split=4[h][b0][b1][b2]', f'[h]crop={WIDTH}:{TOP}:0:0[top]']
    for r in range(3):
        graph.append(f'[b{r}]crop={WIDTH}:{BAND}:0:{TOP+r*BAND}[bar{r}]')
        graph.append(f'[c{3*r}][c{3*r+1}][c{3*r+2}]hstack=inputs=3:shortest=1[row{r}]')
    graph.append('[top][bar0][row0][bar1][row1][bar2][row2]vstack=inputs=7:shortest=1[out]')
    args += ['-filter_complex_threads', '2', '-filter_complex', ';'.join(graph),
             '-map', '[out]', '-an', '-c:v', 'libx264', '-threads', '5', '-g', '60',
             '-preset', 'veryfast', '-crf', '13', '-color_primaries', 'bt709',
             '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
             '-movflags', '+faststart', '-movie_timescale', '90000', '-fps_mode', 'passthrough', str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for i, strip in enumerate(strips(items, length), 1):
            enc.stdin.write(strip)
            if i % 300 == 0:
                print('Grid', i, '/', length, flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Grid encoding failed')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(items, length, path):
    """Require exact frame clocks, then compare every image to the proper source."""
    if count_frames(path, (WIDTH, HEIGHT)) != length:
        raise ValueError('Unexpected grid length')
    peaks = np.zeros(len(items))
    with ExitStack() as stack:
        sources = [stack.enter_context(luma(v.path)) for v in items]
        movie = stack.enter_context(luma(path))
        last = [None] * len(items)
        for n in range(length):
            frame = read(movie, WIDTH, HEIGHT)
            for i, view in enumerate(items):
                if n < view.frames:
                    last[i] = read(sources[i], TW, TH)
                x, y = i % 3 * TW, TOP + BAND + (i // 3) * (TH + BAND)
                err = cv2.norm(frame[y:y+TH, x:x+TW], last[i], cv2.NORM_L1) / (TW * TH)
                if err > 3:
                    raise ValueError(f'Grid mismatch at frame {n}, slot {i+1}, luma MAE {err:.3f}')
                peaks[i] = max(peaks[i], err)
    return dict(width=WIDTH, height=HEIGHT, fps=FPS, frames=length, duration_s=length / FPS,
                speed=1, camera='head', sha256=digest(path), color_space='bt709',
                source_index='min(grid_frame, frames - 1), zero-based', cells=[
                    dict(slot=i+1, id=v.scan_id, name=v.name, size_ldh_mm=v.size_mm,
                         label_face=v.face, tilt_deg=v.tilt,
                         source=str(v.path.relative_to(path.parent)), sha256=digest(v.path),
                         frames=v.frames, held_frames=length-v.frames, verified_frames=length,
                         peak_luma_mae=float(peaks[i])) for i, v in enumerate(items)])


def make(folder, still):
    items = list(views(folder))
    length = max(v.frames for v in items)
    dest = folder / 'K200-nine.mp4'
    temp = dest.with_suffix('.tmp.mp4')
    tick = min(length-1, max(0, round(still * FPS))) if still is not None else length // 2
    encode(items, length, temp)
    report = verify(items, length, temp)
    report.update(still_frame=tick, still_time_s=tick/FPS)
    data = subprocess.check_output([str(FF/'ffmpeg'), '-v', 'error', '-xerror',
                                    '-ss', f'{tick/FPS:.9f}', '-i', str(temp), '-frames:v', '1',
                                    '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
    Image.frombytes('RGB', (WIDTH, HEIGHT), data).save(dest.with_suffix('.jpg'), quality=97, subsampling=0)
    temp.replace(dest)
    (folder / 'grid.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('Verified', length, 'frames in all nine views ·', dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=SIM / 'results/rgbd9-band')
    parser.add_argument('--still', type=float, help='Snapshot time in seconds (default midpoint)')
    options = parser.parse_args()
    make(options.folder, options.still)
