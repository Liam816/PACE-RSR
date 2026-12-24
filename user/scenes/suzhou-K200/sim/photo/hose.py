"""Head-view transparent PU air lines. Purely optical: never mutate mjData."""
import cv2
import numpy as np
from scipy.interpolate import BSpline

from capture23.registration import MODELS, sensor
from capture23.verify import project


# Each rest guide runs from the push-in elbow to the strap on the forearm,
# in tool-local millimetres. The two routings have different slack. Estimated
# from sparse hand-marked centreline samples across wrist poses, not a
# time-indexed animation. The sag response is a local linear approximation
# for the recorded operating range, not a tube dynamics solver.
_RIGHT = np.array([
    [18, 0, 209], [18, 0, 179], [12.44, -15.83, 142.51],
    [-5.2, -60.52, 104.43], [-15.03, -93.4, 39.56], [6.37, -132.25, -45.61],
    [29.06, -133.8, -148.77], [33.84, -94.95, -249.57],
    [19.66, -70.61, -330.07], [0, -31, -395]])
_LEFT = np.array([
    [18, 0, 209], [18, 0, 179], [2.84, 6.55, 134.15],
    [-36.06, 43.33, 86.06], [-47.64, 119.46, 31.02], [-18.33, 194.08, -40.73],
    [11.28, 222.41, -125.43], [10.08, 178.6, -220.54],
    [5.06, 111.14, -313.54], [0, 31, -395]])
_RESPONSE_R = np.array([
    [20.79, -18.31, 19.68], [4.25, -33.38, -10.86], [86.04, -28.08, -38.45],
    [1.27, -.49, -8.09], [62.8, 6.65, -31.23], [-25.45, 26.62, -53.63],
    [-9.48, -8.02, -3.11], [0, 0, 0], [-90.51, 96.12, 20.05]])
_RESPONSE_L = np.array([[-33.71, -4.41, -53.69], [5.52, 21.37, 5.54], [6.55, -45.81, 1.98]])
_MEAN_R = [.05418, -.19962, -.21941, .24526, .14642, .72423, -.96307, 0, .10739]
_MEAN_L = [.17224, -.88887, -.25473]
_FOREARM = np.array([0, 0, 0, 0, .025, .12, .3, .55, .85, 1])[:, None]
_SLACK = np.array([0, 0, .07, .32, .75, 1, 1, .6, .2, 0])[:, None]
_BASIS = BSpline(np.r_[0., 0, 0, np.arange(8.), 7, 7, 7], np.eye(10), 3)(np.linspace(0, 7, 55))
_RADIUS = .0051


def _curve(tcp, forearm, right):
    r, t = tcp.xmat.reshape(3, 3), forearm.xmat.reshape(3, 3)
    if right:
        pose = np.concatenate([r[2], r[0], r.T @ t[:, 1]])
        sag = (pose - _MEAN_R) @ _RESPONSE_R
        points = _RIGHT + _SLACK * sag
    else:
        sag = (r[2] - _MEAN_L) @ _RESPONSE_L
        points = _LEFT + _SLACK * sag
    tool = points @ r.T * .001 + tcp.xpos
    side = 1 if right else -1
    basis = np.array([[0, -side, 0], [side, 0, 0], [0, 0, 1]])
    wrist = (points + [0, 0, 131]) @ basis @ t.T * .001 + forearm.xpos
    return _BASIS @ (tool + _FOREARM * (wrist - tool))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-8)


def _footprints(uv, radius, shape):
    """Antialiased segment coverage with one centreline sample per pixel."""
    h, w = shape
    u0, u1 = uv[:-1], uv[1:]
    pad = np.maximum(radius[:-1], radius[1:])[:, None] + .6
    lo = np.floor(np.minimum(u0, u1) - pad).astype(int).clip([0, 0], [w, h])
    hi = np.ceil(np.maximum(u0, u1) + pad).astype(int).clip([0, 0], [w, h])
    width, height = (hi - lo).T
    count = width * height
    i = np.repeat(np.arange(len(count)), count)
    k = np.arange(len(i)) - (count.cumsum() - count)[i]
    x = lo[i, 0] + k % width[i]
    y = lo[i, 1] + k // width[i]
    dx, dy = (u1 - u0).T
    a, b = x - u0[i, 0], y - u0[i, 1]
    t = ((a*dx[i] + b*dy[i]) / np.maximum((dx*dx + dy*dy)[i], 1.e-8)).clip(0, 1)
    dist = np.hypot(a - dx[i]*t, b - dy[i]*t)
    r = radius[i] + (radius[i+1] - radius[i])*t
    alpha = (.5 + r - dist).clip(0, 1)
    hits = np.flatnonzero(alpha)
    pixel = x + w*y
    order = hits[np.lexsort((dist[hits], pixel[hits]))]
    keep = order[np.diff(pixel[order], prepend=-1) != 0]
    u = np.copysign(dist[keep]/r[keep], (dx[i]*b - dy[i]*a)[keep])
    return x[keep], y[keep], i[keep], t[keep], u, alpha[keep]


class Hose:
    """Render the air lines in calibrated head RGB with metric range occlusion."""

    def __init__(self, m):
        self.eye, self.axes = sensor('head')
        self.arms = [(m.body('suction_'+s).id, m.body('Link5_'+s).id, s == 'R')
                     for s in ('R', 'L')]

    def apply(self, d, rgb, depth):
        out = rgb.copy()
        for tool, arm, right in self.arms:
            curve = _curve(d.body(tool), d.body(arm), right)
            self._draw(out, depth, curve)
        return out

    def _draw(self, out, depth, curve):
        optical = (curve - self.eye) @ self.axes
        # Limit the calibration polynomial to the lens neighbourhood. Beyond
        # the field of view it can otherwise map the elbow back onto the image.
        z = np.maximum(.1, optical[:, 2])
        optical[:, :2] = np.clip(optical[:, :2]/z[:, None], [-1.1, -.85], [1.1, .85])*z[:, None]
        uv = project(optical @ self.axes.T + self.eye)
        # Correct the apparent tube width for off-axis viewing.
        tangent = _unit(np.gradient(uv, axis=0))
        normal = tangent[:, ::-1] * [-1, 1]
        tilt = (normal * optical[:, :2]).sum(1) / z
        radius = MODELS['head']['fx'] * _RADIUS * np.sqrt(1 + tilt**2) / z
        x, y, i, t, u, alpha = _footprints(uv, radius, depth.shape)
        if not len(i):
            return

        def at(values):
            return values[i] + t * (values[i+1] - values[i])

        distance = at(np.linalg.norm(curve - self.eye, axis=1))
        surface = distance - _RADIUS * np.sqrt(np.maximum(0, 1-u*u))
        alpha *= ((depth[y, x] - surface) / .003 + .5).clip(0, 1)

        # Thin hollow wall. Distort the local background across the bore,
        # darken the rim, then add two narrow reflected strips from the shop.
        offset = at(radius) * u * (.95 - 2.6*u*u)
        mx = x + at(normal[:, 0]) * offset
        my = y + at(normal[:, 1]) * offset
        refracted = cv2.remap(out, mx.astype('f')[:, None], my.astype('f')[:, None],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        light = _unit([1.1, .5, 4.] - curve)
        view = _unit(self.eye - curve)
        axis = _unit(np.gradient(curve, axis=0))
        # A cylinder mirrors a light when the half-vector is normal to its axis.
        error = at((axis * (light + view)).sum(1))
        specular = 122*np.exp(-((error-.03)/.105)**2) + 31*np.exp(-(error/.37)**2)
        streaks = np.exp(-((u+.31)/.28)**2) + .61*np.exp(-((u-.56)/.21)**2)
        rim = np.exp(-((np.abs(u)-.85)/.2)**2)
        tint = 13 + (52 + specular)*streaks - 5*rim
        tube = refracted*(.74 - .11*rim[:, None]) + tint[:, None] + [2, 0, 4]
        color = out[y, x] + alpha[:, None]*(tube.clip(0, 255) - out[y, x])
        out[y, x] = color.round().astype('uint8')
