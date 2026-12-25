"""Packed carton physics must survive MJCF reload including live friction."""
from pathlib import Path
import tempfile
import unittest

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
