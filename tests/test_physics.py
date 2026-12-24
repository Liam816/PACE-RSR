"""Exercise the foundation independently of any user scene or dataset."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest


HAS_BACKEND = all(find_spec(name) for name in ("mujoco", "numpy"))
if HAS_BACKEND:
    import mujoco as mj
    import numpy as np

    from foundation.physics import MuJoCoEngine
    from foundation.physics.limits import project_interval, project_radius


@unittest.skipUnless(HAS_BACKEND, "Requires MuJoCo and NumPy")
class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <body>
                  <joint name="x" type="slide" axis="1 0 0"/>
                  <geom type="box" size="0.1 0.1 0.1" mass="1"/>
                </body>
              </worldbody>
              <actuator><motor joint="x"/></actuator>
            </mujoco>
        """)

    def test_sequence_and_seek_match_direct_integration(self):
        commands = np.array([[1.], [0.], [-2.], [1.]])
        engine = MuJoCoEngine(self.model, commands)
        direct = mj.MjData(self.model)
        for row in commands:
            direct.ctrl[:] = row
            mj.mj_step(self.model, direct)
        for _ in range(2):
            engine.advance(4)
            np.testing.assert_array_equal(engine.data.qpos, direct.qpos)
            np.testing.assert_array_equal(engine.data.qvel, direct.qvel)
            engine.advance(1)
            self.assertEqual(engine.index, 1)
            self.assertAlmostEqual(engine.data.time, self.model.opt.timestep)

    def test_feedback_and_reset(self):
        engine = MuJoCoEngine(self.model)
        engine.step([2.])
        self.assertGreater(engine.data.qpos[0], 0.)
        engine.reset()
        self.assertEqual(engine.index, 0)
        self.assertEqual(engine.data.qpos[0], 0.)
        self.assertEqual(engine.data.ctrl[0], 0.)
        with self.assertRaises(ValueError):
            engine.step([1., 2.])
        with self.assertRaises(ValueError):
            engine.advance(-1)
        with self.assertRaises(ValueError):
            MuJoCoEngine(self.model, np.ones((2, 3)))

    def test_stops_preserve_inward_and_tangential_velocity(self):
        data = SimpleNamespace(qpos=np.array([7., -1., 2., 3., 4.]),
                               qvel=np.array([-2., -1., 7., 1.]))
        project_interval(data, [1, 2], [0, 1], 0., 1.)
        project_radius(data, np.array([[3, 4]]), np.array([[2, 3]]), 1.)
        np.testing.assert_allclose(data.qpos, [7., 0., 1., .6, .8])
        np.testing.assert_allclose(data.qvel, [0., -1., 4., -3.])
