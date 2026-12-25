"""Render a 30 Hz head stream directly from a saved 1 kHz free rollout."""
import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np

from photo import sensors
from photo.engine import Vec, ptr, float32, sha, SIM
from rollout.review import FF, FPS, check_stream
from turn_box.deck import empty_cell
from turn_box.kvdb import sample_steps
from . import assets
from .align import Instrumented, PROFILE, adjust, response


class ScanSurface:
    def setup_scan(self):
        self.half = float32(self.m.geom('carton_collision').size)
        self.scan = C.CDLL(str(SIM/'work/rgbd9/sensor.dylib')).scanPass
        self.scan.argtypes = [Vec]*13
        self.scan.restype = None
        # The 3600-px atlas is minified to ~150-220 px per panel. Band-limit
        # it once on upload, before the four subpixel samples per camera ray.
        paper, = np.flatnonzero(self.materials == 8)
        ref = self.studio.refs[paper]
        if ref[5] is None or any(x is None for x in ref[6]):
            raise ValueError('Expected indexed UVs and RGB/ORM/normal maps')
        for tex in ref[6]:
            cv2.GaussianBlur(tex, (7, 7), 1.42, dst=tex)

    def trace(self, inputs):
        self.scan(self.studio.scene, *map(ptr, inputs), ptr(self.half))


class ScanCamera(ScanSurface, Instrumented):
    def __init__(self, q, xml):
        # Same exposure controller as turn_box.batch_render, on the true clock.
        gain = 1. + .099*np.exp(-np.square((q[:, -6]-.54)/.235))
        for i in range(1, len(gain)):
            gain[i] = .92*gain[i-1]+.08*gain[i]
        super().__init__(q, gain.__getitem__, cell=empty_cell, xml=xml)
        self.lut = response(json.loads(PROFILE.read_text())['rgb_offsets'])
        self.setup_scan()

    def image(self, i):
        rgb, mask = super().image(i)
        return adjust(rgb, self.tags, self.lut), mask


def render(folder):
    start = monotonic()
    model = folder/'scene.xml'
    data = folder/'trajectory.npz'
    summary = json.loads((folder/'summary.json').read_text())
    if not summary['success']:
        raise RuntimeError(f'Unsuccessful trajectory in {folder}')
    with np.load(data, allow_pickle=False) as a:
        t = a['time']
        np.testing.assert_allclose(t, np.arange(len(t))/1000, rtol=0, atol=1e-7)
        tick = sample_steps(t)
        n = len(tick)
        obs = {}
        for key in a.files:
            array = a[key]
            if array.ndim and len(array) == len(t):
                obs[key] = array[tick]
    cam = sensors.camera('top', obs['qpos'], model, scan=True)
    scan_index = summary['scan']['index']
    np.testing.assert_allclose(cam.half, assets.half(scan_index), atol=1e-7)
    tmp = folder/'head.tmp.mp4'
    args = [str(FF/'ffmpeg'), '-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s','640x480','-framerate',str(FPS),'-i','-','-vf',
            'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
            '-crf','12','-threads','2','-g','60','-preset','fast','-colorspace','bt709',
            '-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
            '-movflags','+faststart','-movie_timescale','90000',str(tmp)]
    bounds = []
    counts = []
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for i in range(n):
            rgb, _ = cam.image(i)
            pixels = np.uint8(cam.tags == 8)
            bounds.append(cv2.boundingRect(pixels))
            counts.append(cv2.countNonZero(pixels))
            enc.stdin.write(rgb.tobytes())
            if i in (0, n//2, n-1):
                print(f'{folder.name}  {i+1}/{n}  {monotonic()-start:.1f}s', flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Head encoding failed')
    check_stream(tmp, (640, 480), n)
    if min(counts) == 0:
        raise ValueError('Carton entirely occluded')
    np.savez_compressed(folder/'observations.npz', tick=tick, pts=np.arange(n)/FPS,
                        visible_carton_px=counts, carton_xywh=bounds, **obs)
    tmp.replace(folder/'head.mp4')
    info = dict(alignment=sensors.signature('top', True), camera='head', width=640, height=480, fps=FPS, frames=n,
                last_tick=int(tick[-1]), min_visible_carton_px=min(counts),
                scan=assets.meta(scan_index), profile_sha256=sha(PROFILE),
                sha256={p:sha(folder/p) for p in (
                    'scene.xml','trajectory.npz','observations.npz','head.mp4')})
    (folder/'video.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', nargs='+', type=int, choices=range(1,10), default=range(1,10))
    p.add_argument('--folder', type=Path, default=SIM / 'results/rgbd9-band')
    args = p.parse_args()
    cv2.setNumThreads(1)
    for number in args.only:
        render(args.folder/f'{number:02d}')
