"""Replay the Dec 23 poses at the front camera clock and check only visible pixels."""
import json
from pathlib import Path
import cv2
import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d
from capture23.model import XML
from optics import Render
from photo.fisheye import NAME, Fisheye, VIDEO, RHO, X, Y, SIM, MODELS
from rgbd9.align import TRAIN, TEST, fit, adjust, response

FIT = Path(__file__).with_name('front-fit.json')


def benchmark(refit=False):
    cv2.setNumThreads(1)
    m = mj.MjModel.from_xml_path(str(XML))
    q = np.load(SIM/'results/dec23/capture.npz')['qpos']
    times = np.load(SIM.parent/'data/dec23/data/measurements.npz')['observation.camera_time']
    h, f = times.T - np.array([[MODELS[k]['host_read_minus_pose_ms']/1000]
                              for k in ('head', NAME)])
    q = interp1d(h, q, axis=0)(f.clip(h[0], h[-1]))
    q[:, -4:] /= np.linalg.norm(q[:, -4:], axis=1, keepdims=True)
    cam = Fisheye(q, m, fitted=False)
    raw = Render(m, 2, 2, use_preferences=False)
    def samples(indices):
        cap = cv2.VideoCapture(str(VIDEO))
        try:
            for i in range(max(indices)+1):
                if not cap.grab():
                    raise IOError(i)
                if i in indices:
                    rgb, _ = cam.image(i)
                    yield i, cap.retrieve()[1][:, :, ::-1], None, rgb, cam.tags
        finally:
            cap.release()
    if refit:
        FIT.write_text(json.dumps(fit(samples(TRAIN)), separators=(',', ':'))+'\n')
    lut = response(json.loads(FIT.read_text()))
    totals = {}
    for i, real, _, rgb, tags in samples(TEST):
        pair = [raw.frame(cam.d, NAME), adjust(rgb, tags, lut)]
        valid = RHO <= 1
        masks = dict(circle=valid, edge=RHO>.80, workspace=(Y>215)&(Y<365)&(X>165),
                     arm=(tags>=0)&(tags<7), cups=tags==7, carton=tags==8)
        for key, mask in masks.items():
            mask = mask & valid
            row = totals.setdefault(key, np.zeros(5))
            row[0] += mask.sum()
            for j, image in enumerate(pair):
                gray = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
                row[1+2*j] += cv2.absdiff(gray(real), gray(image))[mask].sum()
                row[2+2*j] += cv2.absdiff(real, image)[mask].sum()/3
    return {k: dict(zip(('raw_gray','raw_rgb','aligned_gray','aligned_rgb'),
                        (v[1:]/v[0]).round(3).tolist())) for k,v in totals.items()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true')
    print(json.dumps(benchmark(parser.parse_args().refit), indent=2))
