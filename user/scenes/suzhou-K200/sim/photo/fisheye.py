"""Fixed front lens in its own optical frame. No moving RGB replay."""
import json
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np

from capture23.registration import sensor, table
from onboard import MODELS, angular_radius
from photo.engine import SIM, float32
from photo.plate import X, Y, _put
from rgbd9.align import Instrumented, adjust, response
from rgbd9.render import ScanSurface
from tables import DEPTH, DECK_LENGTH, H, LINE_LENGTH

VIDEO = SIM.parent/'data/dec23/videos/observation.images.fisheye_1/chunk-000/file-000.mp4'
NAME = 'front_fisheye'
K = MODELS[NAME]
CX, CY, RADIUS = K['aperture_cx_cy_radius']
RHO = np.hypot(X-CX, Y-CY)/RADIUS


def project(xyz):
    origin, axes = sensor(NAME)
    x, y, z = np.moveaxis((xyz-origin) @ axes, -1, 0)
    r = np.hypot(x, y)
    scale = angular_radius(np.arctan2(r, z), K['distortion'])/np.maximum(r, 1.e-9)
    return np.stack([K['cx']+K['fx']*x*scale, K['cy']+K['fy']*y*scale], -1)


@lru_cache(None)
def empty_plate():
    # Clear windows for left arm, right arm and rollers are disjoint.
    cap = cv2.VideoCapture(str(VIDEO))
    def window(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        frames = []
        for _ in range(5):
            ok, bgr = cap.read()
            if not ok:
                raise IOError(f'Cannot read fisheye calibration {VIDEO} at {i}')
            frames.append(bgr[:, :, ::-1])
        return np.median(frames, axis=0).astype('f')
    try:
        plate, left, right, rollers = map(window, (0, 1770, 480, 1140))
    finally:
        cap.release()
    _put(plate, left, [(108,208),(159,163),(229,164),(232,206),(169,224),
                       (165,243),(108,243)], .9)
    _put(plate, right, [(379,150),(504,163),(512,240),(455,235),(390,219)], 1.)
    _put(plate, rollers, [(372,260),(437,257),(491,266),(483,318),(409,333),
                          (382,315)], .8)
    # Unseen patches behind the hoses and the stationary spare package.
    mask = np.zeros(X.shape, 'B')
    cv2.fillPoly(mask, [np.int32(p) for p in (
        [(115,232),(140,239),(159,252),(166,306),(117,299)],
        [(451,235),(493,237),(489,267),(450,260)],
        [(110,240),(122,239),(149,304),(125,299)])], 1)
    mask[RHO > .994] = 0
    plate = cv2.inpaint(plate.astype('B'), mask, 4, cv2.INPAINT_TELEA).astype('f')
    _put(plate, plate, [(448,265),(493,245),(496,270),(473,289),(451,281)],
         1., (-26., 12., 1., 1.))
    return plate


def deck(m, eye, direction):
    # Move the measured deck into the simulated cell via the optical rays.
    # Below the rim continue the displacement smoothly down to the lens edge.
    depth = (H-eye[2])/np.minimum(-.001, direction[:, :, 2])
    world = eye + direction*depth[:, :, None]
    body = m.body('table_transfer')
    yaw = 2*np.arctan2(body.quat[3], body.quat[0]) + np.pi/2
    def axes(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c,-s],[s,c]])
    local = (world[:, :, :2]-body.pos[:2]) @ axes(yaw)
    x, y = np.moveaxis(local, -1, 0)
    edge = np.minimum.reduce([DEPTH/2-np.abs(x), DECK_LENGTH/2-y,
                              DECK_LENGTH/2+LINE_LENGTH+y])
    reflect = np.where(y < -DECK_LENGTH/2, .36, .96)
    geometry = float32(np.stack([np.where(edge>=0, depth, 10.), reflect], -1))
    tx, ty, theta = table()
    world[:, :, :2] = local @ axes(theta).T + [tx, ty]
    dx, dy = np.moveaxis(project(world), -1, 0) - [X, Y]
    blend = (np.clip((Y-202)/63, 0, 1)*np.clip((1-RHO)*20, 0, 1)
             * np.clip((X-133)/36, 0, 1)*np.clip((409-Y)/52, 0, 1))
    plate = cv2.remap(empty_plate(), float32(X+blend*dx*np.clip((DEPTH/2+.018-x)/.125,0,1)), float32(Y+blend*dy),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return plate, geometry


class Fisheye(Instrumented):
    sensor_name = NAME

    def __init__(self, q, model, fitted=True):
        self.lut = response(json.loads(Path(__file__).with_name("front-fit.json").read_text())) if fitted else None
        super().__init__(q, lambda i: 1., xml=model, cell=None)
        self.noise *= 1.55

    def background(self):
        return deck(self.m, self.eye, self.direction)

    def shutter_options(self):
        return dict(projection=project)

    def image(self, i):
        rgb, mask = super().image(i)
        # The plate has already passed through the sensor. Apply the brighter
        # front-camera response and peripheral softness to new coverage only.
        weight = cv2.GaussianBlur(self.fg[:, :, 3], (3, 3), .55)
        gain = 1.35 - .084*RHO**4
        lift = np.array([13., 12., 13.], 'f')
        rendered = np.clip(rgb*gain[:, :, None]+lift, 0, 255).astype('B')
        soft = cv2.GaussianBlur(rendered, (5, 5), .94)
        cv2.copyTo(soft, np.uint8(RHO > .84), rendered)
        im = cv2.blendLinear(rendered, rgb, weight, 1-weight)
        if self.lut is not None:
            im = adjust(im, self.tags, self.lut)
        im[RHO>1] = self.plate[RHO>1]
        return im, mask


class ScanFisheye(ScanSurface, Fisheye):
    def __init__(self, q, model):
        super().__init__(q, model)
        self.setup_scan()
