"""Packed carton physics must survive MJCF reload including live friction."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from build import HALF, SEAM
from . import dynamics, heavy, scene


class Packing(unittest.TestCase):
    def test_distribution(self):
        for key in range(60):
            d = dynamics.sample(HALF, key)
            self.assertEqual(d, dynamics.sample(HALF, key))
            self.assertAlmostEqual(sum(d['cells_kg'])+d['shell_kg'], d['mass_kg'])
            self.assertLess(np.linalg.norm(d['com_m']), .05)
            self.assertGreater(np.linalg.norm(d['com_m']), 0.)
            a,b,c = np.linalg.eigvalsh(d['inertia_kg_m2'])
            self.assertTrue(0<a<=b<=c<a+b)

    def test_replay_metadata_and_contact_friction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = heavy.apply(scene.calibrated_scene())
            dynamics.apply(root, 783)
            folder = Path(tmp)
            m = scene.compile_scene(root, folder/'scene.xml')
            row = dynamics.metadata(m)
            dynamics.verify(folder, row)
            with self.assertRaises(ValueError):
                dynamics.verify(folder, dict(row, mass_kg=15))
            d = row['dynamics']
            engine = heavy.Engine(m, np.tile(m.key_ctrl[0], (100,1)))
            for y, mu in ((SEAM-.45, d['rollers_mu']), (SEAM, (d['steel_mu']+d['rollers_mu'])/2),
                          (SEAM+.45, d['steel_mu'])):
                engine.reset()
                engine.d.qpos[-6] = y
                engine.advance(60)
                actual = [c.friction[0] for c in engine.d.contact if engine.deck in c.geom]
                self.assertTrue(actual)
                np.testing.assert_allclose(actual, mu, atol=1e-6)
            m.body('carton').mass[0] = 15.
            with self.assertRaises(AssertionError):
                dynamics.describe(m)


class RecordedPacking(unittest.TestCase):
    """Check cross-platform recordings without compiling or stepping MuJoCo."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.root = ET.fromstring('<mujoco><body name="carton"><geom name="carton_collision" '
                                  'size=".24 .18 .13"/></body></mujoco>')
        dynamics.apply(self.root, 783)
        self.d = dynamics.sample(np.array([.24, .18, .13]), 783)
        self.row = dict(mass_kg=self.d['mass_kg'], dynamics=self.d)

    def check(self):
        ET.ElementTree(self.root).write(self.folder/'scene.xml')
        dynamics.verify(self.folder, self.row)

    def set_axes(self, quat):
        self.d['axes_wxyz'] = quat
        self.root.find('.//inertial').set('quat', ' '.join(map(str, quat)))

    def test_equivalent_principal_axes_and_quaternion_sign(self):
        w, x, y, z = self.d['axes_wxyz']
        self.set_axes([-w, -x, -y, -z])
        self.check()
        # Flip two principal axes by rotating the principal frame 180° around X.
        self.set_axes([-x, w, z, -y])
        self.check()
        self.d['axes_wxyz'] = [w, x, y, z]
        with self.assertRaisesRegex(ValueError, 'Changed dynamics field quat'):
            self.check()

    def test_rotation_changes_and_nonunit_quaternions_fail_even_if_xml_matches(self):
        original = self.d['axes_wxyz']
        for quat in ([1., 0., 0., 0.], [2*v for v in original]):
            with self.subTest(quat=quat), self.assertRaisesRegex(ValueError, 'Stale dynamics'):
                self.set_axes(quat)
                self.check()

    def test_absolute_bound_only_for_derived_fields(self):
        for field, attr in [('com_m', 'pos'), ('principal_kg_m2', 'diaginertia')]:
            values = self.d[field]
            values[0] = float(np.nextafter(values[0], np.inf))
            self.root.find('.//inertial').set(attr, ' '.join(map(str, values)))
        self.d['inertia_kg_m2'][0][0] += 1.e-13
        self.check()
        self.d['inertia_kg_m2'][0][0] += 2.e-12
        with self.assertRaisesRegex(ValueError, 'Stale dynamics'):
            self.check()

    def test_random_draws_are_exact(self):
        for field in ('shell_kg', 'mass_kg', 'pressure_pa', 'fill_s', 'cup_mu'):
            original = self.d[field]
            self.d[field] = float(np.nextafter(original, np.inf))
            self.row['mass_kg'] = self.d['mass_kg']
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Stale dynamics'):
                self.check()
            self.d[field] = original
