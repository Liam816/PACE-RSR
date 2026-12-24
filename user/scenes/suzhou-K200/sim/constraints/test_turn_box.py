"""Regression tests for constraints, including short events hidden at video rate."""
from types import SimpleNamespace
import unittest

import numpy as np

from build import HALF, AJ
from turn_box.task import sample
from .core import Episode, Violation
from .turn_box import TurnBox, footprint, transport


class TurnTests(unittest.TestCase):
    def test_seeded_wrist(self):
        starts = [sample(i) for i in range(32)]
        angles = {p.wrist_deg for p in starts}
        self.assertEqual(starts[0],sample(0))
        self.assertEqual(len(angles),32)
        self.assertTrue(168 <= min(angles) < max(angles) <= 172)
        self.assertEqual({p.flip for p in starts},{0,1})

    def test_cumulative_forward_motion(self):
        with self.assertRaisesRegex(Violation,"outward"):
            transport(np.r_[1.4, np.linspace(1.3,1.3001,40), 1.25], .00005)

    def test_all_edges_and_inclusive_limit(self):
        for axis in (0,1):
            for sign in (-1,1):
                q = np.array([[0.,0.,0.,1.,0.,0.,0.]])
                q[0,axis] = sign*(1.-HALF[axis]+.0999)
                footprint(q,np.zeros(2),np.ones(2),.2)
                q[0,axis] += sign*.0001
                with self.assertRaisesRegex(Violation,"overhang"):
                    footprint(q,np.zeros(2),np.ones(2),.2)

    def test_hard_cap_even_with_legacy_override(self):
        self.assertEqual(TurnBox().overhang_limit_m,.100)
        q = np.array([[1.-HALF[0]+.100,0.,0.,1.,0.,0.,0.]])
        for limit in (.100, .200):
            with self.assertRaisesRegex(Violation,"overhang"):
                footprint(q,np.zeros(2),np.ones(2),limit)

    def test_rotated_corner(self):
        a = np.pi/8
        q = np.array([[.94,0.,0.,np.cos(a),0.,0.,np.sin(a)]])
        with self.assertRaisesRegex(Violation,"overhang"):
            footprint(q,np.zeros(2),np.ones(2),.2)

    def test_both_rolls_hold_other_joints(self):
        n = 32
        m = SimpleNamespace(key_ctrl=np.zeros((1,14)),jnt_range=np.tile([-5.,5.],(105,1)))
        events = dict(turn_end_i=4,approach_i=6,pull_i=8,lock_i=10,off_i=12,
                      peel_end_i=14,ready_i=16,reorient_i=18,flip_back_end_i=22,
                      push_i=24,center_i=26,return_start_i=28,return_i=30)
        u = np.zeros((n,14))
        u[:,11] = np.deg2rad(np.interp(np.arange(n),[0,4,6,16,18,22],[0,-170,-170,-180,-180,0]))
        q = np.zeros((n,105))
        q[:,AJ] = u
        data = dict(ctrl=u,qpos=q)
        rule = TurnBox().wrists
        rule(Episode(m,data,events))
        for name,index in (("ctrl",(2,9)), ("qpos",(20,AJ[5])), ("ctrl",(18,11))):
            altered = {k:v.copy() for k,v in data.items()}
            altered[name][index] += .1
            with self.subTest(field=name,index=index), self.assertRaises(Violation):
                rule(Episode(m,altered,events))

    def test_contact_rules(self):
        n = 12
        inputs = dict(touch=np.zeros((n,2),bool), hit=np.zeros((n,2)),
                      sealed=np.zeros((n,2,14),bool), side_cos=np.ones(n),
                      edge_clearance=np.full(n,.022), seal_side=np.ones(n,bool),
                      tool_bottom=np.ones((n,2)), valves=np.zeros((n,2),bool),
                      unexpected={},qpos=np.tile([0.,0.,0.,1.,0.,0.,0.],(n,1)))
        inputs["touch"][[4,10],1] = True
        events = dict(approach_i=3,peel_end_i=6,push_i=9)
        turn = TurnBox()
        turn.contacts(Episode(None,inputs,events))
        for key,ix,val in (("sealed",(4,0,2),True),("touch",(10,0),True),
                           ("side_cos",4,0.),("seal_side",4,False),
                           ("edge_clearance",10,0.),("tool_bottom",(4,0),.11),
                           ("valves",(10,1),True),("touch",(8,0),True)):
            with self.subTest(field=key), self.assertRaises(Violation):
                altered = {k:v.copy() for k,v in inputs.items()}
                altered[key][ix] = val
                turn.contacts(Episode(None,altered,events))

    def test_peel_and_residual_seal(self):
        n = 48
        model = SimpleNamespace(opt=SimpleNamespace(timestep=.001))
        events = dict(off_i=15,peel_end_i=41,pull_i=10)
        a = dict(valves=np.zeros((n,2),bool),sealed=np.zeros((n,2,14),bool),
                 touch=np.zeros((n,2),bool),vac_force=np.zeros((n,2,14)),
                 right_normal=np.zeros((n,3)),pads=np.zeros((n,2,3)),
                 compression=np.zeros((n,2,14)),qpos=np.zeros((n,7)))
        a["valves"][5:15,1]=True
        a["sealed"][7:22,1,0]=True
        a["sealed"][7:25,1,7]=True
        a["touch"][7:27,1]=True
        theta=np.deg2rad(np.arange(n)-15)
        a["right_normal"][:,0]=np.cos(theta)
        a["right_normal"][:,2]=np.sin(theta)
        a["pads"][:,1,0]=-.001*np.arange(n)
        turn=TurnBox()
        turn.release(Episode(model,a,events))
        for key,ix,val in (("right_normal",slice(15,24),[1,0,0]),
                           ("right_normal",(slice(None),2),-np.sin(theta)),
                           ("sealed",slice(15,None),False),("vac_force",(16,1,5),-1.)):
            with self.subTest(field=key), self.assertRaises(Violation):
                altered = {k:v.copy() for k,v in a.items()}
                altered[key][ix] = val
                turn.release(Episode(model,altered,events))


if __name__ == "__main__":
    unittest.main()
