"""Diverse physical setups, segregated correction windows and normal-speed grids."""
from dataclasses import replace
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from constraints.core import Violation
from .approach_check import ApproachGuard, check_approach
from .collect_varied import SingleLabel
from .parcel import FACES
from .setups import check_layout, draw, mixed_layout
from .varied_grid import Readings


class Setups(unittest.TestCase):
    def test_balanced_and_reproducible(self):
        for first in (1,9,27,300):
            for salt in (None,0,10,47):
                plan=mixed_layout(first,9,salt)
                self.assertEqual(plan,mixed_layout(first,9,salt))
                cases=[(c,draw(first+i,c)[0]) for i,c in enumerate(plan)]
                check_layout(cases)
                # The normal in the scene, including half-turns, should be
                # antiparallel to the pad axis used to solve the pickup IK.
                for setup,start in cases:
                    R=Rotation.from_quat(np.roll(start.pose[3:],-1))
                    grip=R.apply(FACES[setup.grip][1])
                    alpha=np.radians(start.phi-90.*setup.long_grip)
                    np.testing.assert_allclose(-grip,[np.cos(alpha),np.sin(alpha),0],atol=1e-10)
                    label=FACES[setup.label][1]
                    end=SingleLabel(setup=setup).target_yaw_deg-90.+180*setup.flip
                    normal=Rotation.from_euler('z',end,degrees=True).apply(label)
                    np.testing.assert_allclose(normal,[-1.,0.,0.],atol=1e-10)
        self.assertNotEqual(mixed_layout(1,9,2),mixed_layout(1,9,3))

    def test_duplicates_and_missing_faces_are_errors(self):
        plan=mixed_layout(1,9)
        cases=[(c,draw(1+i,c)[0]) for i,c in enumerate(plan)]
        with self.assertRaisesRegex(ValueError,'pose diversity'):
            check_layout([(cfg,cases[0][1]) for cfg,_ in cases])
        with self.assertRaisesRegex(ValueError,'coverage'):
            check_layout([(replace(cfg,label='+X'),start) for cfg,start in cases])

    def test_only_contact_on_designated_hand_counts(self):
        n=1001
        a=dict(qpos=np.zeros((n,7)),touch=np.zeros((n,2),bool),
               sealed=np.zeros((n,2,14),bool),valves=np.zeros((n,2),bool))
        ev=dict(peel_end_i=10,push_i=20,corner_i=300,relay_i=400,repush_i=650,recorner_i=900)
        dx=np.zeros(n-1)
        for i,j,hand in [(100,250,0),(460,600,1),(700,840,0)]:
            dx[i:j]=.00006
            a['touch'][i:j,hand]=True
        a['qpos'][1:,0]=np.cumsum(dx)
        rule=SingleLabel(setup=mixed_layout(1,9)[2])
        result=rule.travel(a,ev)
        np.testing.assert_allclose(result['correction_strokes_mm'],[9.,8.4,8.4])
        for j,hand in [(180,0),(555,1),(790,0)]:
            a['touch'][j,hand]=False
            with self.assertRaises(Violation):
                rule.travel(a,ev)
            a['touch'][j,hand]=True

    def test_right_entry_checks_every_tick_and_disabled_geometries(self):
        names = ([f'cup_R_{j:02d}' for j in range(14)]
                 + ['shell_R_mount','shell_R_rail','shell_R_elbow','spacer_R']
                 + [f'hull_Link{j}_R' for j in range(1,8)])
        geoms = ''.join(f'<geom name="{name}" size=".01" contype="0" conaffinity="0"/>'
                        for name in names)
        m = mj.MjModel.from_xml_string(
            '<mujoco><option timestep=".001"/><worldbody><site name="pad_R"/>'
            + geoms + '<body><joint type="slide" axis="1 0 0"/>'
            '<geom name="carton_collision" type="box" size=".05 .05 .05"/>'
            '</body></worldbody></mujoco>')
        q = np.full((4001,1),.20)
        q[3001:] = .065
        ok = check_approach(m,q,0)
        self.assertAlmostEqual(ok['descent_mm']['cups'],140.)
        self.assertAlmostEqual(ok['insertion_mm']['tool'],5.)
        for step,position in [(1501,.159),(3000,.159),(3001,.059),(4000,.059)]:
            with self.subTest(step=step):
                bad=q.copy()
                bad[step]=position
                with self.assertRaisesRegex(Violation, f'step {step}'):
                    ApproachGuard(m,0).check(bad[step],step)
                with self.assertRaisesRegex(Violation, f'step {step}'):
                    check_approach(m,bad,0)

    def test_relay_captions(self):
        stages=dict(corner_i=1,relay_i=2,repush_i=3,recorner_i=4,square_i=5,lock_i=6)
        r=Readings(np.arange(7),None,None,None,0.,0,stages,np.zeros(7,bool))
        self.assertEqual([r.stage(i) for i in range(6)],
                         ['左手侧拨','左手换面','右手送回','左手侧拨','左手换面','右手居中'])
