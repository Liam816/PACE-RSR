"""Build a time-checked review copy without overlaying the camera pixels."""
from pathlib import Path
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from foundation.runtime import ffmpeg_dir
from fonts import font

SIM = Path(__file__).resolve().parents[1]
FF = ffmpeg_dir(SIM.parent)
OUT = SIM / 'results/rollout'
WIDTH, HEIGHT, BAR, FPS = 960, 720, 104, 30
PAPER, SECONDARY, ACCENT = '#f5f6f8', '#acb2bd', '#ffb040'


def check_stream(path, size, n):
    info = json.loads(subprocess.check_output([
        str(FF/'ffprobe'), '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,duration,color_space:packet=pts_time',
        '-of', 'json', str(path)]))
    stream, = info['streams']
    if ((stream['width'], stream['height']) != size or stream['avg_frame_rate'] != f'{FPS}/1'
            or stream.get('color_space') != 'bt709' or abs(float(stream['duration']) - n/FPS) > 1.e-5):
        raise ValueError(f'Unexpected video properties in {path}: {stream}')
    pts = np.sort([float(item['pts_time']) for item in info['packets']])
    np.testing.assert_allclose(pts, np.arange(n)/FPS, atol=1.e-6, rtol=0)


def text(draw, x, y, value, size, weight=500, color=PAPER, anchor='lm', latin=False):
    draw.text((x, y), value, font=font(size, weight, latin), fill=color, anchor=anchor)


def digits(draw, x, y, value, size, color=PAPER):
    """Use equal advances for numerals so the signs and decimal points stay still."""
    face = font(size, 580, True)
    for c in reversed(value):
        advance = face.getlength('0' if c.isdigit() else '+' if c == '−' else c)
        draw.text((round(x-advance/2), y), c, font=face, fill=color, anchor='mm')
        x -= advance


def signed(value, precision):
    rounded = round(float(value), precision)
    return f'{rounded:+.{precision}f}'.replace('-', '−') if rounded else f'{0:.{precision}f}'


def background():
    strip = Image.new('RGB', (WIDTH, BAR), '#0e1116')
    draw = ImageDraw.Draw(strip)
    for x in (290, 464, 653):
        draw.line((x, 26, x, 83), fill='#363b43')
    text(draw, 25, 32, 'K200', 19, 660, latin=True)
    text(draw, 90, 31, '仿真', 17, 480, SECONDARY)
    text(draw, 315, 31, '密封吸盘', 17, 480, SECONDARY)
    text(draw, 490, 31, '标签面偏角', 17, 480, SECONDARY)
    text(draw, 679, 31, '箱心偏差', 17, 480, SECONDARY)
    text(draw, 936, 31, '640 × 480  px', 16, 470, SECONDARY, 'rm', True)
    for x, axis in ((680, 'X'), (821, 'Y')):
        text(draw, x, 71, axis, 20, 560, SECONDARY, latin=True)
    return strip


def telemetry(base, i, a):
    strip = base.copy()
    draw = ImageDraw.Draw(strip)
    n = len(a['time'])
    length = round((i+1)/n * WIDTH)
    draw.rectangle((0, 0, WIDTH-1, 3), fill='#383c44')
    if length:
        draw.rectangle((0, 0, length-1, 3), fill=ACCENT)
    phase = str(a['phase'][i])
    size = 26
    while size > 12 and font(size, 600).getlength(phase) > 242:
        size -= 1
    text(draw, 24, 69, phase, size, 600, ACCENT)
    cs = round(float(a['time'][i])*100)
    digits(draw, 265, 32, f'{cs//6000:02d}:{cs//100%60:02d}.{cs%100:02d}', 19, SECONDARY)
    left, right = a['valves'][i]
    valve = ('双阀开' if left else '右阀开') if right else ('左阀开' if left else '阀关')
    count = int(np.count_nonzero(a['sealed'][i]))
    digits(draw, 349, 71, str(count), 28)
    text(draw, 358, 70, '个', 17, 480, SECONDARY)
    text(draw, 442, 70, valve, 17, 500, ACCENT if left or right else SECONDARY, 'rm')
    digits(draw, 619, 71, signed(a['angle_error_deg'][i], 2) + '°', 27)
    error = a['center_px'][i] - a['image_center_px']
    for x, v in zip((799, 939), error, strict=True):
        digits(draw, x, 71, signed(v, 1), 25)
    return strip


def make(out=OUT):
    with np.load(out/'episode.npz', allow_pickle=False) as data:
        fields = {'time': (), 'phase': (), 'angle_error_deg': (), 'center_px': (2,),
                  'valves': (2,), 'sealed': (2,14)}
        a = {k: data[k] for k in fields}
        a['image_center_px'] = (data['image_center_px'].reshape(2) if 'image_center_px' in data
                                else np.array([319.5, 239.5]))
    n = len(a['time'])
    if n == 0 or any(a[k].shape != (n, *tail) for k, tail in fields.items()):
        raise ValueError('Need one telemetry sample per recorded camera frame')
    if not (np.isfinite(a['angle_error_deg']).all() and np.isfinite(a['center_px']).all()):
        raise ValueError('Nonfinite label or centre coordinates')
    # Positions may have been sampled at the nearest 1 ms physics tick.
    np.testing.assert_allclose(a['time'], np.arange(n)/FPS, atol=.000501, rtol=0)
    head, movie = out/'head.mp4', out/'K200-rollout.mp4'
    tmp = movie.with_suffix('.tmp.mp4')
    check_stream(head, (640,480), n)
    filters = (
        f'[0:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,format=yuv420p[view];'
        '[1:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p[bar];'
        '[view][bar]vstack=inputs=2:shortest=1[result]')
    args = [str(FF/'ffmpeg'), '-v','error','-y','-xerror','-i',str(head),
            '-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{BAR}','-framerate',str(FPS),
            '-i','pipe:0','-filter_complex_threads','2','-filter_complex',filters,'-map','[result]',
            '-c:v','libx264','-threads','4','-preset','fast','-crf','13','-g','60',
            '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-color_range','tv',
            '-fps_mode','passthrough','-movflags','+faststart','-movie_timescale','90000',str(tmp)]
    base = background()
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for i in range(n):
            proc.stdin.write(telemetry(base, i, a).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Review video encoding failed')
    check_stream(tmp, (WIDTH, HEIGHT+BAR), n)
    # Decode the exact last presentation frame, independent of GOP length.
    final = subprocess.check_output([
        str(FF/'ffmpeg'),'-v','error','-xerror','-i',str(tmp),'-vf',f'select=eq(n\\,{n-1})',
        '-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    still = Image.frombytes('RGB', (WIDTH,HEIGHT+BAR), final)
    tmp.replace(movie)
    still.save(movie.with_suffix('.jpg'), quality=97, subsampling=0)
    print(f'Checked {n} frames at {FPS} fps · {movie}')


if __name__ == '__main__':
    make()
