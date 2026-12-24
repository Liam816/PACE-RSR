"""Run from sim with python -m unittest constraints.test_clearance."""
import json
import unittest
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from turn_box.scene import calibrated_scene
from .clearance import _groups, audit_clearances


class ClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = mj.MjModel.from_xml_string(ET.tostring(calibrated_scene(), encoding='unicode'))

    def test_matches_unpruned_distances(self):
        poses = np.repeat(self.m.key_qpos[:1], 7, axis=0)
        for side in 'LR':
            poses[:, self.m.joint('Joint2_' + side).qposadr[0]] = np.deg2rad(
                [-40, -45, -43, -40, -60, -55, -40])
        result = audit_clearances(self.m, poses)
        json.dumps(result, allow_nan=False)
        d = mj.MjData(self.m)
        for key, pairs in _groups(self.m).items():
            ids = [(self.m.geom(a).id, self.m.geom(b).id) for a, b in pairs]
            distances = []
            for pose in poses:
                d.qpos[:] = pose
                mj.mj_fwdPosition(self.m, d)
                distances.append(min(mj.mj_geomDistance(self.m, d, a, b, 100., None)
                                     for a, b in ids))
            self.assertAlmostEqual(result[key]['distance_mm'], min(distances) * 1000, places=6)

    def test_one_step_crossing_outside_midpoint(self):
        poses = np.repeat(self.m.key_qpos[:1], 513, axis=0)
        for side in 'LR':
            poses[263, self.m.joint('Joint2_' + side).qposadr[0]] = np.deg2rad(-70)
        with self.assertRaisesRegex(ValueError, r"arm_to_arm .*'frame': 263, .*distance_mm.*points_m"):
            audit_clearances(self.m, poses)

    def test_deck_and_noncup_contacts(self):
        poses = self.m.key_qpos[:1].copy()
        poses[0, self.m.joint('Joint1_L').qposadr[0]] = np.deg2rad(45)
        with self.assertRaisesRegex(ValueError, 'L_arm_to_deck'):
            audit_clearances(self.m, poses)
        d = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m, d, 0)
        mj.mj_fwdKinematics(self.m, d)
        poses = self.m.key_qpos[:1].copy()
        poses[0, -7:-4] = d.geom('shell_R_rail').xpos
        with self.assertRaisesRegex(ValueError, 'R_noncup_to_box'):
            audit_clearances(self.m, poses)


if __name__ == '__main__':
    unittest.main()
