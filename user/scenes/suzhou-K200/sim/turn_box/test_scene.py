"""Check the loaded model against independent recorder and URDF data."""
import unittest
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import build
from .scene import HOME, calibrated_scene, compile_scene


class RegisteredModel(unittest.TestCase):
    def test_mount_and_home(self):
        with tempfile.NamedTemporaryFile(dir=build.D,suffix=".xml") as tmp:
            model = compile_scene(calibrated_scene(),tmp.name)
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, 0)
        mj.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        with np.load(build.D.parent/"data/dec23/data/measurements.npz") as f:
            measured = f["observation.state"][0]
        np.testing.assert_allclose(HOME, measured, atol=np.deg2rad(.002))
        np.testing.assert_allclose(data.qpos[build.AJ], HOME, atol=1e-10)
        np.testing.assert_allclose(data.ctrl, HOME, atol=1e-10)
        urdf = ET.parse(build.SOURCE)
        for side, sign in (("L", 1), ("R", -1)):
            tcp = model.body("TCP_Link_"+side)
            origin = urdf.find(f"joint[@name='JointTCP_{side}']/origin")
            xyz, rpy = (np.fromstring(origin.get(k), sep=" ") for k in ("xyz", "rpy"))
            np.testing.assert_allclose(tcp.pos, xyz, atol=1e-9)
            np.testing.assert_allclose(Rotation.from_quat(np.roll(tcp.quat,-1)).as_matrix(),
                                       Rotation.from_euler("xyz", rpy).as_matrix(), atol=1e-9)
            tool = model.body("suction_"+side)
            self.assertEqual(tool.parentid[0], tcp.id)
            np.testing.assert_allclose(tool.quat, [2**-.5, 0, 0, sign*2**-.5], atol=1e-9)
            self.assertAlmostEqual(tool.pos[2]+model.site("pad_"+side).pos[2], .179244)
            self.assertEqual(model.geom("shell_"+side+"_rail").bodyid[0], tool.id)
        self.assertAlmostEqual(model.body("Lift").pos[2], 0.)
        deck = data.geom("table_surface")
        rx = np.abs(deck.xmat.reshape(3,3)[0]) @ model.geom("table_surface").size
        self.assertAlmostEqual(deck.xpos[0] - rx - build.FRONT, .600)


if __name__ == "__main__":
    unittest.main()
