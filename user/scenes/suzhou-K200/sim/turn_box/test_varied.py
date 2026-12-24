"""Seed isolation, physical contact and independent wrist steering."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from build import AJ
from .varied import sample,prepare,pickup,FACE
from .heavy import Engine,MIN_SEALS
from . import parcel


class Varied(unittest.TestCase):
    def test_seed_isolation(self):
        for mode in ("matched","mixed","near","far"):
            pairs=[sample(i,42,mode) for i in range(1,33)]
            self.assertEqual(pairs,[sample(i,42,mode) for i in range(1,33)])
            np.testing.assert_equal(np.ptp([start.pose for start,s in pairs],axis=0),0.)
            for name,minimum in (("offset",.035),("approach_error",6.),("seal_error",.4),
                                 ("preload",.001),("wait",.4),("wrist",12.),("lead",.25),
                                 ("first",.5),("second",.5),("square",.5)):
                self.assertGreater(np.ptp([getattr(s,name) for _,s in pairs]),minimum,name)
        for i in range(10):
            a,s=sample(i,42,'matched')
            b,t=sample(i,42,'near')
            np.testing.assert_array_equal(a.pose,b.pose)
            self.assertEqual(s.wrist,t.wrist)
            self.assertNotEqual(s.lead,t.lead)
            self.assertEqual(s,sample(i,135,'matched')[1])

    def test_full_rim_gate_and_swivel(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'scene.xml'
            start,_=sample(1,42,'near')
            m=prepare(start,path)
            self.assertEqual(m.body('carton').mass[0],parcel.MASS_KG)
            self.assertEqual(FACE,'+Y')
            counts=[]
            for i in (1,4,7):
                start,s=sample(i,42,'near')
                cmd,ev=pickup(m,start,s)
                diff=np.degrees(cmd[ev['off_i'],11]-cmd[ev['pull_i'],11])
                self.assertLess(abs(diff+s.wrist),.04)
                lo,hi=m.jnt_range[AJ].T
                self.assertTrue(np.all((lo<=cmd)&(cmd<=hi)))
                # Include the complete descent so an earlier collision
                # cannot be obscured by resetting at the point of contact.
                e=Engine(m,cmd[7900:ev['pull_i']])
                for j in range(len(e.cmd)):
                    e.step((False,j+7900>=ev['on_i']))
                    if j>=len(e.cmd)-160:
                        self.assertGreaterEqual(int(e.sealed[1].sum()),MIN_SEALS)
                counts.append(int(e.sealed[1].sum()))
            self.assertEqual(counts,[14,13,12])
