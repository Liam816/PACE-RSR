"""Regression tests for the 15 kg carton and the single visible address label."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from build import HALF, Z
from constraints.core import Episode, Violation
from constraints.turn_box import TurnBox
from preferences import FinalAlignment
from tenpack.original_pick import SealedSweep
from . import parcel, vision
from .collect_varied import SingleLabel as Standard
from .setups import Setup
from .scene import calibrated_scene, compile_scene
from .vision import facing, quad, visibility


class SingleLabel(unittest.TestCase):
    def test_signed_world_pose_for_both_transports(self):
        limits=FinalAlignment(.05,5.)
        for face,center,yaw in (('+X',.477,180.),('-X',.477,0.),('+Y',.477,90.),('-Y',.482,-90.)):
            self.assertEqual(parcel.target(face),(center,yaw))
            for rule in (Standard,SealedSweep):
                check=rule(setup=Setup(label=face)).final_pose
                for dy,da,ok in ((.05,5.,True),(-.05,-5.,True),(.05001,0.,False),
                                 (0.,-5.001,False),(0.,180.,False)):
                    with self.subTest(face=face,rule=rule.__name__,dy=dy,da=da):
                        theta=np.radians(yaw+da)/2
                        q=np.array([[1.312,center+dy,Z,np.cos(theta),0.,0.,np.sin(theta)]])
                        ev=dict(final_alignment=limits.snapshot())
                        ep=Episode(None,dict(qpos=q),ev)
                        if ok:
                            result=check(ep)
                            self.assertAlmostEqual(result['final_yaw_deg'],da)
                            self.assertAlmostEqual(result['center_error_mm'],1000*dy)
                            ev['final_alignment']=FinalAlignment(.01,1.).snapshot()
                        with self.assertRaises(Violation):
                            check(ep)

    def test_light_carton_keeps_infeed_yaw_rule(self):
        check=TurnBox().final_pose
        ev=dict(final_alignment=FinalAlignment(.05,5.).snapshot())
        check(Episode(None,dict(yaw=[270.4]),ev))
        with self.assertRaises(Violation):
            check(Episode(None,dict(yaw=[270.6]),ev))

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
                    if face=='+Y':
                        self.check_lock(m, face)

    def check_lock(self, m, face):
        # Real calibrated projection and ray hits, with only RGB evidence stubbed.
        with patch("optics.Render"), patch.object(vision,"appearance",return_value=(.9,50.)) as rgb:
            detect=vision.Detector(m,[parcel.label(face)])
            q=m.key_qpos[0].copy()
            theta=np.radians(86.)/2
            q[-7:]=[1.312,.517,Z+.00005,np.cos(theta),0.,0.,np.sin(theta)]
            self.assertFalse(detect.update(0,q))
            self.assertGreater(abs(facing(detect.view,parcel.label(face))),1.)
            self.assertEqual(detect.run,0)
            good=[True,True,False,True,True,True]
            locked=[detect.update(i*vision.FRAME_STEPS,q,aligned=aligned)
                    for i,aligned in enumerate(good,1)]
            self.assertEqual(locked,[False]*5+[True])
            rgb.return_value=(.05,50.)
            self.assertFalse(detect.update(7*vision.FRAME_STEPS,q,aligned=True))
            self.assertEqual(detect.run,0)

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
