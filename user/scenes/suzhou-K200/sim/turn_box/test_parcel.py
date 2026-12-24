"""Regression tests for the 15 kg carton and the single visible address label."""
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from build import HALF, Z
from . import parcel
from .scene import calibrated_scene, compile_scene
from .vision import facing, quad, visibility


class SingleLabel(unittest.TestCase):
    def test_load_and_label(self):
        with tempfile.TemporaryDirectory() as folder:
            for face in ('+X','-X','+Y','-Y'):
                with self.subTest(face=face):
                    root = parcel.apply(calibrated_scene(), face)
                    m = compile_scene(root, Path(folder)/'scene.xml')
                    b = m.body('carton')
                    self.assertEqual(b.mass[0], 15.)
                    np.testing.assert_allclose(b.inertia, 15./3*(HALF@HALF-HALF**2))
                    np.testing.assert_allclose(m.geom('carton_collision').size, HALF)
                    self.assertEqual(m.geom(parcel.TAG).contype[0], 0)
                    self.assertEqual(m.geom(parcel.TAG).conaffinity[0], 0)
                    self.assertIsNone(root.find(".//geom[@name='carton_labels']"))
                    self.assertEqual(len(root.findall(".//geom[@name='carton_sort_A7']")), 1)
                    self.check_views(m, face)

    def check_views(self, m, face):
        label = parcel.label(face)
        nx, ny, _ = label['normal']
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,0)
        d.qpos[-7:-4] = [1.312, .46939, Z+.00005]
        for side in range(4):
            yaw = np.pi - np.arctan2(ny,nx) + side*np.pi/2
            d.qpos[-4:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            mj.mj_forward(m,d)
            seen = visibility(m,d,label)
            if side == 0:
                self.assertLess(abs(facing(d,label)), 1.)
                self.assertGreaterEqual(seen, .95)
                lo, hi = parcel.bounds(d,face)
                uv = quad(d,label)
                self.assertTrue(np.all((lo<uv)&(uv<hi)))
            else:
                self.assertEqual(seen, 0.)


if __name__ == '__main__':
    unittest.main()
