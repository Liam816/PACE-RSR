"""Pre-motion planning checks using off-grid carton poses, independent of results."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from build import AJ
from . import arms
from .adaptive import Reach, candidates, compensation, plan_grip
from .task import Start, prepare


class AdaptiveGrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nominal=Start(1.357,-.445,-87.,0,170.)
        cls.far=Start(1.363,-.499,-100.,1,170.)
        with tempfile.TemporaryDirectory() as tmp:
            cls.m=prepare(cls.nominal,Path(tmp)/'scene.xml')

    def test_grip_is_pose_dependent(self):
        near=next(candidates(self.m,self.nominal))
        far=next(candidates(self.m,self.far))
        self.assertLess(far.offset_mm,near.offset_mm)
        self.assertGreater(far.dip_deg,near.dip_deg)
        self.assertGreater(far.reach_margin_mm,0.)
        self.assertEqual(far,next(candidates(self.m,replace(self.far,flip=0))))
        self.assertEqual(near,next(candidates(self.m,self.nominal)))

    def test_rims_and_reach(self):
        plan,target,_,cmd=plan_grip(self.m,self.far)
        s=self.far
        point,R=target(s.x,s.y,s.phi,.067)
        fixed=arms.grip(s.x,s.y,s.phi,.067,offset=-.106)
        self.assertLess(Reach(self.m).measure(*fixed)['margin_mm'],0.)
        self.assertGreater(Reach(self.m).measure(point,R)['margin_mm'],0.)
        np.testing.assert_allclose(R[:,0],[np.cos(np.deg2rad(s.phi)),np.sin(np.deg2rad(s.phi)),0.])
        lo,hi=self.m.jnt_range[AJ].T
        self.assertTrue(np.all((lo<=cmd)&(cmd<=hi)))
        self.assertEqual(len(plan.valid_cups),plan.expected_seals)
        tangent=np.cross([0.,0.,1.],R[:,0])
        for i in plan.valid_cups:
            v=self.m.body(f'stem_R_{i:02d}').pos-self.m.site('pad_R').pos
            cup=point+R@v-np.array([s.x,s.y,arms.Z])
            radius=self.m.geom(f'cup_R_{i:02d}').size[0]
            self.assertLess(abs(cup@tangent)+radius,arms.B)
            self.assertLess(abs(cup[2])+radius,arms.H)

    def test_compensation_and_unreachable(self):
        base=replace(self.nominal,phi=-95.)
        high=replace(base,phi=-81.)
        self.assertGreater(compensation(high,10)[0],compensation(base,10)[0])
        self.assertGreater(compensation(base,7)[0],compensation(base,10)[0])
        with self.assertRaises(ValueError):
            plan_grip(self.m,replace(self.far,x=2.))

if __name__=='__main__':
    unittest.main()
