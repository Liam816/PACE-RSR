"""Every time step counts, including single-step excursions between frames."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from build import HALF
from constraints.core import Violation
from constraints.turn_box import DeckGuard, TurnBox, deck_margins, footprint
from .collect_varied import SingleLabel


class TableTests(unittest.TestCase):
    def test_corner_and_online_guard(self):
        deck = SimpleNamespace(pos=np.zeros(3), quat=np.array([1.,0.,0.,0.]),
                               size=np.array([1.,1.,.01]))
        guard = DeckGuard(SimpleNamespace(geom=lambda _: deck))
        states = np.tile([0.,0.,0.,1.,0.,0.,0.], (35,1))
        # Project all eight tilted corners independently of the guard.
        rotation = Rotation.from_euler('xyz',[.015,-.002,np.pi/4])
        corners = (np.indices((2,2,2)).reshape(3,-1).T*2-1)*HALF
        states[13,3:] = np.roll(rotation.as_quat(),1)
        states[13,0] = 1.001-rotation.apply(corners)[:,0].max()
        margins = deck_margins(states,np.zeros(2),np.ones(2))
        self.assertAlmostEqual(margins[13,2],-.001)
        self.assertEqual(footprint(states,np.zeros(2),np.ones(2))["step"],13)
        guard.check(states[0],0)
        guard.check(states[-1],34)
        with self.assertRaisesRegex(ValueError,'reserve .*step 13'):
            guard.check(states[13],13)

    def example(self):
        n = 1200
        a = dict(qpos=np.zeros((n,7)), touch=np.zeros((n,2),bool),
                 sealed=np.zeros((n,2,14),bool), valves=np.zeros((n,2),bool))
        a['touch'][100:1100,0] = True
        a['qpos'][:,0] = 1.335+.000035*np.clip(np.arange(n)-100,0,1000)
        return a, dict(peel_end_i=52,push_i=70,corner_i=1120)

    def test_controlled_correction_only(self):
        a, e = self.example()
        r = SingleLabel().travel(a,e)
        self.assertAlmostEqual(r['correction_mm'],35.)
        self.assertAlmostEqual(r['max_outward_mm'],0.)
        with self.assertRaises(Violation):
            TurnBox().travel(a,e)
        for key,index,value in [('touch',(slice(600,603),0),False),
                                ('touch',(slice(600,603),1),True),
                                ('sealed',(slice(600,603),1,3),True),
                                ('valves',(slice(600,603),0),True)]:
            with self.subTest(key=key,index=index):
                a, e = self.example()
                a[key][index] = value
                with self.assertRaisesRegex(Violation,'outward'):
                    SingleLabel().travel(a,e)

    def test_rebound_and_limits(self):
        for j in (15,53,99,1100,1140):
            with self.subTest(step=j):
                a, e = self.example()
                a['qpos'][j+1:,0] += .000051
                with self.assertRaisesRegex(Violation,'outward'):
                    SingleLabel().travel(a,e)
        a, e = self.example()
        a['qpos'][500:,0] += .00011
        with self.assertRaisesRegex(Violation,'too fast'):
            SingleLabel().travel(a,e)
        a, e = self.example()
        a['qpos'][:,0] *= 2.
        with self.assertRaisesRegex(Violation,'excessive'):
            SingleLabel().travel(a,e)
