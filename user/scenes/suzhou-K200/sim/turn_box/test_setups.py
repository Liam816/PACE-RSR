"""Diverse physical setups, segregated correction windows and normal-speed grids."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
    def test_setup_figure_for_single_and_multi_page_batches(self):
        from . import setup_audit
        for count in (1, 4, 9, 11):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                row = dict(setup={}, start=dict(x=1.35, y=-.3, phi=-76, flip=0, wrist_deg=170.))
                (root/'batch.json').write_text(json.dumps(dict(total=count, trials=[row]*count)))
                for i in range(1, count+1):
                    folder = root/f'{i:02d}'
                    folder.mkdir()
                    (folder/'summary.json').write_text(json.dumps(row))
                with patch.object(setup_audit, 'series', side_effect=lambda folder: folder.name), \
                     patch.object(setup_audit, 'diagram') as plot:
                    setup_audit.audit(root)
                    self.assertEqual(plot.call_count, (count+8)//9)
                    self.assertEqual(plot.call_args_list[0].args[1].name, 'setups.png')
                    if count == 11:
                        self.assertEqual(plot.call_args.args, (['10','11'],root/'setups-02.png'))

    def test_roller_coverage_checks_the_whole_carton(self):
        from build import HALF, SEAM
        for salt in (None,0,3,5,41):
            cases = [(cfg,draw(i,cfg)[0])
                     for i,cfg in enumerate(mixed_layout(1,9,salt),1)]
            rollers = [pose for cfg,pose in cases if cfg.roller]
            self.assertEqual(len(rollers), 2)
            for pose in rollers:
                angle = np.radians(pose.phi)
                extent = HALF[0]*abs(np.sin(angle)) + HALF[1]*abs(np.cos(angle))
                self.assertLessEqual(pose.y+extent, SEAM)
        i = next(i for i,(cfg,_) in enumerate(cases) if cfg.roller)
        cfg,pose = cases[i]
        cases[i] = (cfg,replace(pose,y=SEAM-.04))
        with self.assertRaisesRegex(ValueError,'entirely on rollers'):
            check_layout(cases)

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
