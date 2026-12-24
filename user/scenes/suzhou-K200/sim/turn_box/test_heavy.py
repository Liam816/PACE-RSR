"""Independent loaded grasp regressions on the acquisition and pull segment."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from build import CJ, DT, vec
from constraints.core import ContactLog
from . import arms, heavy, parcel
from .record import record
from .scene import calibrated_scene, compile_scene
from .task import Start


class LoadedGrasp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start = Start(1.350, -.430, -76., 0, 170.)
        root = heavy.apply(parcel.apply(calibrated_scene(), '+Y'))
        carton = root.find(".//body[@name='carton']")
        carton.set("pos", vec(cls.start.pose[:3]))
        carton.set("quat", vec(cls.start.pose[3:]))
        with tempfile.TemporaryDirectory() as folder:
            cls.m = compile_scene(root, Path(folder)/'scene.xml')

    def approach(self, offset):
        def target(x, y, phi, gap=0., z=arms.Z+.019):
            return arms.grip(x, y, phi, gap, z-.013, offset=offset, dip=13.)
        path = arms.pull(self.m, self.start, target, draw=.012)
        return arms.control(self.m, path)[round(12.3/DT):round(14.5/DT)]

    def test_grip(self):
        for offset, count in ((-.053, 12), (-.035, 13), (-.025, 14), (-.110, 0)):
            with self.subTest(offset=offset):
                cmd = self.approach(offset)
                valves = np.tile([False, True], (len(cmd), 1))
                a, engine = record(self.m, cmd, valves)
                self.assertTrue(ContactLog(self.m, 1).data.keys() <= a.keys())
                self.assertTrue(a['touch'][:, 1].any())
                self.assertFalse(engine.breaks)
                self.assertLessEqual(engine.peak_powered_utilization, 1.)
                n = a['sealed'][:, 1].sum(axis=1)
                self.assertTrue(np.all((n == 0) | (n >= heavy.MIN_SEALS)))
                self.assertEqual(n[-1], count)
                if count:
                    self.assertGreater(a['qpos'][-1, -6] - self.start.y, .04)
                    self.assertGreater(engine.peak_tension_N, 0.)
                else:
                    self.assertFalse(a['attached'].any())
                    self.assertFalse(a['vac_force'].any())

    def test_overload_rolls_back_before_moving_carton(self):
        cmd = self.approach(-.035)[:round(1./DT)]
        weak = heavy.Engine(self.m, cmd)
        weak.capacity_N *= .02
        off = heavy.Engine(self.m, cmd)
        for _ in cmd:
            weak.step((False, True))
            off.step((False, False))
        self.assertTrue(weak.breaks)
        self.assertFalse(weak.attached)
        self.assertFalse(weak.d.eq_active.any())
        self.assertFalse(weak.d.qfrc_applied[CJ].any())
        self.assertAlmostEqual(weak.d.time, len(cmd)*DT)
        np.testing.assert_allclose(weak.d.qpos, off.d.qpos, rtol=0, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
