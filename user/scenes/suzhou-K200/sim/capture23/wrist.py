"""Full-length right wrist macro. The mounted camera reads the solved cup skins."""
import argparse
import time

import cv2
import mujoco as mj
import numpy as np

from render import video
from studio import Studio, float32, ptr
from .solve import OUT, XML
from .registration import N

WIDTH, HEIGHT = 800, 600
MOVIE = OUT/'right_wrist.mp4'

# Right tool coordinates. Each setup is azimuth (deg), target Y and Z, camera
# distance, field width (mm) and slope. Up in the image is the inward normal.
GRIP = (-98, -40, -81, 135, 124, .015)
VENT = (9, 4, 110, 128, 151, .005)
PUSH = (97, 40, 110, 111, 96, -.015)
RETURN = (-101, -40, 110, 110, 96, -.01)


def move(start, end, fraction):
    u = np.clip(fraction, 0., 1.)
    u = u**3 * (10 + u*(-15 + 6*u))
    return np.array(start) + u*(np.array(end)-start)


def shot(i):
    # Match-cut on valve-off to show the remaining passive contacts. Keep
    # the camera still in the tool frame while a cup is under load.
    if i < 565:
        return move((-82, -40, -55, 156, 204, .07), GRIP, (i-220)/125)
    if i < 1140:
        return move(VENT, PUSH, (i-785)/145)
    if i < 1521:
        return move(PUSH, RETURN, (i-1140)/172)
    return move(PUSH, (85, 40, 55, 155, 208, .09), (i-1620)/154)


def sensor(d, i):
    az, y, z, dist, width, tilt = shot(i)
    plate = d.body('suction_R').xmat.reshape(3,3)
    origin = d.site('pad_R').xpos
    angle = np.radians(az)
    direction = np.array([tilt, np.sin(angle), np.cos(angle)])
    eye = (np.array([-21, y, z]) + dist*direction)/1000
    forward = -direction/np.linalg.norm(direction)
    right = np.cross([1.,0,0], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera = float32([origin+plate@eye, plate@right, plate@down, plate@forward])
    return camera, dist/width


def frame(studio, d, i, width=WIDTH, samples=2):
    camera, focal = sensor(d, i)
    height = width*3//4
    rgb = np.empty((height,width,3), np.uint8)
    studio.update(d)
    # Slot -2 enables a local softbox and bypasses the static viewpoint cache.
    studio.lib.paintRays(studio.scene,width,height,ptr(camera),width*focal,samples,1,
                         ptr(studio.poses),ptr(rgb),None,-2)
    return cv2.bilateralFilter(rgb,5,21,1.4)


def render(proof=False):
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    q = np.load(OUT/'capture.npz')['qpos']
    assert q.shape == (N, m.nq)
    s = Studio(m, environment_blur=2., wrist=True)
    tmp = MOVIE.with_suffix('.tmp.mp4')
    proc = None if proof else video(tmp, WIDTH, HEIGHT, 30)
    begin = time.monotonic()
    keys = [0,215,318,369,410,530,564,565,600,642,697,745,815,870,945,1068,1098,1140,
            1180,1226,1272,1320,1395,1477,1505,1521,1560,1600,1720,2032]
    panels = []
    try:
        for i in keys if proof else range(N):
            d.qpos[:] = q[i]
            mj.mj_forward(m,d)
            img = frame(s,d,i,320 if proof else WIDTH,1 if proof else 2)
            if proof:
                panels.append(cv2.putText(img[:,:,::-1].copy(), str(i), (10,23),
                                           cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2))
            else:
                proc.stdin.write(img.tobytes())
                if i%100 == 0:
                    print(i, round(time.monotonic()-begin,2),flush=True)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Wrist video encoding failed')
    if proof:
        preview = np.vstack([np.hstack(panels[k:k+5]) for k in range(0,len(keys),5)])
        cv2.imwrite(str(OUT/'wrist-proof.jpg'), preview)
    else:
        tmp.replace(MOVIE)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proof',action='store_true')
    render(p.parse_args().proof)
