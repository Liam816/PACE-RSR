"""Top-face tracking for marvin_20261223_180818_828340, 640x480 at 30 Hz."""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .source import BASE as DATA, WORK as HERE
VIDEO = 'videos/observation.images.head/chunk-000/file-000.mp4'
EXTRINSICS = Path(__file__).with_name('extrinsics.json')
N = 2033
# Arbitrary rectification scale. Size observed on the deskewed images.
SIZE = np.array([190., 142.])
INITIAL = np.array([633., 122., -1., *SIZE])
CORNERS = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
# Sample each of the four long/short edge normals away from the corners.
t = np.linspace(-.94, .94, 34)
EDGE = np.vstack([np.stack([-np.ones_like(t), t], 1), np.stack([t, np.ones_like(t)], 1),
                  np.stack([np.ones_like(t), t], 1), np.stack([t, -np.ones_like(t)], 1)])
NORMAL = np.repeat([[-1, 0], [0, 1], [1, 0], [0, -1]], len(t), axis=0)
OFFSETS = np.arange(-16, 17)
# The tape often saturates the camera. Only count paper on either side for visibility.
u, v = np.meshgrid(np.linspace(-.97, .97, 38), np.linspace(-.95, .95, 24))
PAPER = np.stack((u, v), -1)[abs(v) > .22]


class Camera:
    def __init__(self, dataset):
        k = json.loads((dataset/'meta/marvin.json').read_text())['camera_calibration']
        self.K = np.array([[k['fx'], 0, k['ppx']], [0, k['fy'], k['ppy']], [0, 0, 1.]])
        self.d = np.array(k['coefficients'])
        self.R = np.array(json.loads(EXTRINSICS.read_text())['head']['T_chassis_optical'])[:3, :3]
        yy, xx = np.mgrid[0:320, 0:820]
        self.mapping = self.pixels(np.stack([xx, yy], -1)).astype(np.float32)

    def pixels(self, points):
        # Map the rectified pixel grid back onto the raw head image. Only
        # orientation and lens intrinsics are required, not absolute height.
        p = points.reshape(-1, 2)
        rays = np.column_stack([563.17-p[:, 1], 260.22-p[:, 0], np.full(len(p), -264.66)])
        pix = cv2.projectPoints(rays @ self.R, np.zeros(3), np.zeros(3), self.K, self.d)[0]
        return pix.reshape(points.shape)


def rot(angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def transform(q, grid):
    return grid*(q[3:]/2) @ rot(q[2]) + q[:2]


def fit(image, prediction, lifting):
    """Robust normal-direction alignment of all four edges on the rectified plane."""
    q = prediction.copy()
    # The near end lifts while the far end stays down. Relax its apparent
    # long-axis dimension so the fit follows the raised rim, not background.
    prior = np.diag([.45, .45, 1., .045 if lifting else 1.8, 1.8])
    target = np.r_[prediction[:3], SIZE]
    for sigma in (10, 7, 5, 4, 3):
        rotation = rot(q[2])
        normals = NORMAL @ rotation
        points = EDGE*(q[3:]/2) @ rotation
        lines = (points+q[:2])[:, None, :] + normals[:, None, :]*OFFSETS[None, :, None]
        f = cv2.remap(image, lines.astype('f'), None, cv2.INTER_LINEAR).astype('f')
        inside, outside = f[:, :-4], f[:, 4:]
        contrast = inside-outside
        brown = inside[:, :, 2]-inside[:, :, 0]
        valid = np.clip((brown-6)/30, .02, 1) * (outside[:, :, 1] > 3)
        edge = np.sqrt(np.mean(contrast**2, axis=2)+(.8*(contrast[:, :, 2]-contrast[:, :, 0]))**2)
        dx = OFFSETS[2:-2]
        score = np.minimum(edge, 85.) * valid * np.exp(-dx**2/(2*sigma**2))
        # Quadratic subpixel maximum along each normal.
        b = np.argmax(score, axis=1)
        r = np.arange(len(b))
        lo = score[r, np.maximum(b-1, 0)]
        hi = score[r, np.minimum(b+1, len(dx)-1)]
        mid = score[r, b]
        delta = dx[b] + .5*(hi-lo)/np.maximum(.01, 2*mid-hi-lo)
        weight = np.sqrt(np.clip((mid-3)/35, 0, 1))
        dtheta = (normals[:, 0]*points[:, 1]-normals[:, 1]*points[:, 0])*np.pi/180
        J = np.column_stack([normals, dtheta, .5*np.abs(NORMAL)])
        w = weight
        for _ in range(3):
            step = np.linalg.solve((J.T*w) @ J+prior, (J.T*w) @ delta+prior @ (target-q))
            w = weight/(1+((J @ step-delta)/(3. if sigma > 5 else 2))**2)
        q += step
    return q


def track(dataset):
    cam = Camera(dataset)
    video = cv2.VideoCapture(str(dataset/VIDEO))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == N
    q = np.empty((N, 5))
    visibility = np.empty(N)
    for i in range(N):
        ok, f = video.read()
        assert ok and f.shape[:2] == (480, 640)
        bird = cv2.remap(f, cam.mapping, None, cv2.INTER_LINEAR)
        # During approach the hand hides nearly the whole visible portion
        # of a stationary box. Reacquire from the same anchor at each frame.
        pred = INITIAL if i < 400 else q[i-1]+.7*(q[i-1]-q[i-2])*[1, 1, 1, 0, 0]
        q[i] = fit(bird, pred, 552 <= i < 648)
        pix = cam.pixels(transform(q[i], PAPER)).astype('f').reshape(1, -1, 2)
        sample = cv2.remap(f, pix, None, cv2.INTER_LINEAR)
        h, s, b = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)[0].T
        visibility[i] = ((h > 2) & (h < 26) & (s > 28) & (b > 38)).mean()
    video.release()
    # Confirmed stationary stretches, including the two occluded intervals.
    for start, stop in [(0, 400), (658, 1058), (1115, 1231), (1290, 1351),
                        (1414, 1473), (1535, 1555), (1610, 1708), (1765, N)]:
        visible = visibility[start:stop] > .7
        q[start:stop] = np.median(q[start:stop][visible], axis=0)
    q = gaussian_filter1d(q, 1.15, axis=0, mode='nearest')
    corners = cam.pixels(np.array([transform(p, CORNERS) for p in q]))
    center = cam.pixels(q[:, :2])
    yaw = np.rad2deg(np.unwrap(np.deg2rad(q[:, 2]))) - q[0, 2]
    yaw[0] = 0.
    assert np.max(abs(np.diff(yaw))) < 3 and np.max(np.linalg.norm(np.diff(center, axis=0), axis=1)) < 7
    return dict(center_px=center, corners_px=corners, yaw_deg=yaw, visibility=visibility)


# Independent pixel read-offs from raw head images. None of these points
# enters the estimator. For partial frames mark only unobstructed corners.
CHECK = {
    0: [(510, 219), (555, 277), None, None],
    500: [(404, 246), None, (600, 269), (509, 222)],
    780: [(242, 310), (381, 330), (393, 237), (292, 226)],
    1100: [(195, 340), (345, 326), (320, 234), (215, 239)],
    1300: [(369, 330), (426, 262), (306, 222), (234, 266)],
    1600: [(388, 342), (391, 259), (244, 247), (199, 319)],
    2032: [(403, 340), (392, 258), (240, 252), (207, 331)],
}


def verify(dataset, result):
    center, corners, yaw, visibility = [result[k] for k in ('center_px', 'corners_px', 'yaw_deg', 'visibility')]
    errors = [np.linalg.norm(corners[i, j]-p) for i, a in CHECK.items() for j, p in enumerate(a) if p]
    print(len(errors), 'visible corners, pixel P50/P90/max', np.percentile(errors, [50, 90, 100]))
    ids = [0, 280, 430, 500, 550, 639, 708, 780, 1100, 1250, 1300, 1400, 1500, 1600, 1740, 2032]
    video = cv2.VideoCapture(str(dataset/VIDEO))
    panels = []
    for i in range(N):
        if not video.grab():
            raise EOFError(i)
        if i not in ids:
            continue
        print(i, center[i].round(2), round(yaw[i], 2), round(visibility[i], 2))
        f = video.retrieve()[1]
        c = np.rint(corners[i]).astype(np.int32)
        xy = np.rint(center[i]).astype(np.int32)
        cv2.polylines(f, [c], True, (174, 242, 24), 1, cv2.LINE_AA)
        cv2.circle(f, c[0], 3, (0, 190, 255), -1, cv2.LINE_AA)
        cv2.drawMarker(f, xy, (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        x, y = min(488, xy[0]), xy[1]
        crop = f[y-85:y+85, x-152:x+152]
        label = np.full((32, 304, 3), (50, 41, 30), np.uint8)
        cv2.putText(label, f'#{i:04d}    {yaw[i]:5.1f} deg     {visibility[i]:3.0%}', (9, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .53, (228, 239, 239), 1, cv2.LINE_AA)
        panels.append(np.vstack([label, crop]))
    video.release()
    cv2.imwrite(str(HERE/'track.jpg'), np.vstack([np.hstack(panels[i:i+4]) for i in range(0, len(panels), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATA)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    HERE.mkdir(parents=True, exist_ok=True)
    result = track(args.dataset)
    verify(args.dataset, result)
    np.savez_compressed(HERE/'track.npz', **result)
