"""Static far field for the fixed Dec 23 camera.

One time-independent plate estimated from twenty samples in four clear
windows of the same take. The 640 x 480 recording is already in the
calibrated sensor's pixel grid. Hand-annotated polygons select the clear
parts of each temporal median. A few permanently occluded background
furnishings are approximated by the adjacent unoccupied workstation.
The static floor and table supports are retained below the near rim.
The hands, transfer surface, conveyor and moving parcel belong to the
ray-traced pass. This calibration is only valid for this fixed camera.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

VIDEO = (Path(__file__).resolve().parents[2] / 'data/dec23/videos'
         / 'observation.images.head/chunk-000/file-000.mp4')
H, W = 480, 640
Y, X = np.mgrid[:H, :W].astype(np.float32)


def _samples():
    # Gains relative to t=17 s estimated from the wall,
    # lockers, dark painted trim, and rear office workspace.
    windows = ((50, .976), (518, 1.), (684, .99), (1206, .864))
    keep = {first+k: first for first, _ in windows for k in (0, 3, 6, 9, 12)}
    samples = {first: [] for first, _ in windows}
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        if not cap.isOpened():
            raise IOError(VIDEO)
        for i in range(max(keep)+1):
            if not cap.grab():
                raise EOFError(i)
            if i in keep:
                ok, pixels = cap.retrieve()
                if not ok or pixels.shape != (H, W, 3):
                    raise ValueError(f'Invalid head frame {i}')
                samples[keep[i]].append(pixels[:, :, ::-1])
    finally:
        cap.release()
    return {start: np.median(np.asarray(samples[start]), axis=0).astype(np.float32)*gain
            for start, gain in windows}


def _put(img, src, polygon, sigma=.75, offset=None):
    # Patches in camera coordinates. Offset and scale describe the pitch
    # of the office furniture where seats remain occupied for the full take.
    alpha = np.zeros((H, W), np.float32)
    cv2.fillPoly(alpha, [np.int32(polygon)], 1.)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)[:, :, None]
    if offset:
        dx, dy, sx, sy = offset
        src = cv2.remap(src, X*sx+dx, Y*sy+dy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101)
    img += alpha*(src-img)


def _office(group):
    # The left hand clears the office only in the second half of the take.
    # In the right wall and image margin it is the converse.
    img = group[50].copy()
    left, right = group[1206], group[518]
    _put(img, right, [(398, 0), (639, 0), (639, 253), (480, 247), (470, 165), (393, 140)], 2.)
    _put(img, group[684], [(444, 181), (639, 205), (639, 253), (430, 244)], 2.)
    _put(img, left, [(0, 0), (185, 0), (185, 128), (134, 157), (130, 182),
                      (80, 205), (53, 230), (0, 233)], 1.3)
    # Empty corridor, unobstructed while the right hand clears the wall.
    _put(img, left, [(209, 0), (282, 0), (279, 44), (218, 46)], 1.)
    # Recover the screen in the second row and the backs of the chairs
    # from the neighboring unoccupied workstation. The pitch is adjusted
    # for the change of apparent depth within the office.
    _put(img, left, [(207, 35), (261, 34), (268, 45), (265, 50),
                      (239, 50), (235, 64), (229, 70), (198, 60)], .62,
         (-53., 7., .846, .929))
    # View over the desks. Retain the physical left screen and chair
    # where visible, replacing the occluded strip behind them only.
    _put(img, left, [(169, 49), (200, 52), (204, 59), (230, 69), (225, 91),
                      (204, 101), (184, 100), (151, 83), (158, 63)],
         .72, (110., -2., 1., 1.))
    _put(img, left, [(198, 59), (224, 60), (223, 67), (234, 73),
                      (235, 82), (228, 84), (218, 78), (203, 75)], .48)
    _put(img, left, [(126, 61), (162, 61), (165, 71), (167, 95),
                      (154, 107), (142, 107), (137, 95)],
         .56, (94.4, 5.2, 1.1, 1.))
    _put(img, left, [(150, 95), (200, 94), (205, 101), (206, 111),
                      (161, 116), (146, 116)],
         .59, (125., -16., 1., 1.15))
    _put(img, left, [(136, 112), (158, 109), (165, 117), (166, 121), (136, 120)],
         .50, (147., -8., .94, 1.))
    _put(img, left, [(174, 102), (185, 98), (199, 101), (209, 104), (208, 114),
                      (205, 118), (186, 116), (181, 123), (165, 123), (164, 111)], .5)
    # Empty space and castors under the same desk. Keep cables at right.
    _put(img, left, [(141, 133), (210, 131), (219, 150), (215, 176),
                      (184, 179), (178, 185), (151, 186), (138, 169)],
         1., (119, 1, 1., 1.))
    return img


def _extent(img):
    # Extend the static scene a few pixels behind the registered deck to
    # accommodate the small geometric difference between scan and capture.
    # Everything inside the deck is a holdout, never a playback source.
    lower = 379.6 + .05*X
    upper = 230.7 + .024*X
    left = 30 + (380-Y)*.806
    inside = (Y>=upper) & (Y<lower+1) & (X>=left-1.)
    floor = (Y>upper) & (Y<lower+1) & (X<left+9.)
    behind = np.minimum(Y, upper-1-np.minimum(np.maximum(Y-upper, 0)*.6, 8))
    support = np.maximum(Y, lower+8)
    near = cv2.remap(img, X, support, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    far = cv2.remap(img, X, behind, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ground = cv2.remap(img, np.minimum(X, left-3-.3*np.maximum(X-left, 0)), Y,
                       cv2.INTER_LINEAR)
    fill = np.where((Y>lower-30)[:, :, None], near, far)
    img[inside] = fill[inside]
    img[floor] = ground[floor]
    # Use just the neutral value of metal outside the moving reflections.
    # The original recording can have green bounced light from the cups.
    static_trim = (Y>=lower-2) & (Y<lower+20) & (X>554)
    trim = img[static_trim]
    trim[:, 1] = np.minimum(trim[:, 1], .5*(trim[:, 0]+trim[:, 2])+5.)
    img[static_trim] = trim
    # The neutral holdout stays under the ray traced metal and rollers.
    # Edge guard bands continue the static surfaces for antialiasing.
    band = np.minimum.reduce([lower-Y, Y-upper, X-left])
    a = np.clip((band-10.)/12., 0., 1.)[:, :, None]
    img += a*(112.-img)
    return img


@lru_cache(None)
def _build():
    samples = _samples()
    scene = _extent(_office(samples))
    return np.uint8(np.clip(scene+.5, 0, 255))


def background():
    """Return a fresh H×W×3 RGB uint8 static field at the 17 s exposure."""
    return _build().copy()
