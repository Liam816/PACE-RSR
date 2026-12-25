"""Surface-bound witness lines, cap rebates and small forearm identification marks."""
import weakref

import cv2
import numpy as np


def _stamp():
    # A small two-line transfer, generated once in cylindrical UV space.
    mask = np.zeros((72, 160), np.uint8)
    cv2.putText(mask, 'K200', (4, 43), cv2.FONT_HERSHEY_DUPLEX, 1.8, 255, 5, cv2.LINE_AA)
    cv2.putText(mask, 'ROBOTICS', (6, 68), cv2.FONT_HERSHEY_DUPLEX, .92, 210, 3, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (13, 13), 2.75)


def _line(d, width):
    return np.exp(-.5 * (d / width)**2)


class Seams:
    """Shade only the first visible white shell at the centre of each camera pixel."""

    def __init__(self, head):
        self.head = weakref.proxy(head)
        self.print = _stamp()
        self.parts = []
        for j, geom in enumerate(head.studio.ids):
            g = head.m.geom(geom)
            name = head.m.body(g.bodyid[0]).name
            if name[:5] in ('Link5', 'Link6', 'Link7') and g.name.endswith('_white'):
                self.parts.append((j, name))

    def apply(self, rgb, idx, dist):
        head = self.head
        for j, name in self.parts:
            hits = cv2.findNonZero(cv2.compare(idx, j, cv2.CMP_EQ))
            if hits is None:
                continue
            u, v = hits[:, 0, :].T
            body = head.d.body(name)
            rot = body.xmat.reshape(3, 3)
            if name == 'Link5_R':
                # Exactly match Head.pose's render-only shell correction.
                rot = rot @ np.diag([-1., -1., 1.])
            world = head.eye + head.direction[v, u] * dist[v, u, None]
            x, y, z = ((world-body.xpos) @ rot * 1000).T
            if name.startswith('Link5'):
                gain = self._forearm(x, y, z)
            elif name.startswith('Link6'):
                gain = 1 - .24 * _line(np.abs(z)-43, .96)
            else:
                gain = self._cap(x, y, z)
            rgb[v, u] = (rgb[v, u] * gain[:, None]).round().clip(0, 255).astype('uint8')
        return rgb

    def _forearm(self, x, y, z):
        # Recess and returning edge of the mould split, in local millimetres.
        gain = 1 - .285*_line(z+131, .80) + .048*_line(z+129.3, .94)
        zone = (z < -222) & (z > -256)
        if np.any(zone):
            # Repeat on opposite sides of the curved shell.
            angle = (np.arctan2(y[zone], x[zone]) + 1.34 + np.pi/2) % np.pi - np.pi/2
            mx = 80 + angle*244
            my = 36 - (z[zone]+239)*4.5
            ink = cv2.remap(self.print, mx.astype('f')[:, None], my.astype('f')[:, None],
                            cv2.INTER_LINEAR)[:, 0]
            gain[zone] *= 1 - ink*(.72/255.)
        return gain

    @staticmethod
    def _cap(x, y, z):
        # Ring on each end and the circumferential joint behind the rim.
        r = np.hypot(x, y)
        a = np.abs(z)
        ring = _line(r-34, 1.) * (a > 67)
        edge = _line(a-55, 1.13) * (r < 47)
        return 1 - .155*ring - .28*edge
