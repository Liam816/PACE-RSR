"""Exercise the CPU renderer with a synthetic model and no scene assets."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = os.environ.get("PSR_LIBRARY_DIR")
HAS_BACKEND = all(find_spec(name) for name in ("mujoco", "numpy", "cv2", "trimesh"))
if HAS_BACKEND:
    import mujoco as mj
    import numpy as np

    from foundation.rendering import Renderer
    from foundation.rendering.lens import lens


class DiscoveryTests(unittest.TestCase):
    def test_import_without_site_packages(self):
        subprocess.run(
            [sys.executable, "-E", "-S", "-c", "import foundation.rendering"],
            cwd=ROOT,
            check=True,
        )


@unittest.skipUnless(HAS_BACKEND, "Requires MuJoCo, NumPy, OpenCV and trimesh")
class CameraTests(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <camera name="eye" pos="0 0 2"/>
                <geom type="box" size=".1 .1 .1" pos="-.3 .3 .2" rgba="0 1 0 1"/>
                <body pos="0 0 .15">
                  <freejoint/>
                  <geom type="sphere" size=".15" rgba="1 0 0 1"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        self.profile = dict(projection="perspective", resolution=[97, 71],
                            cx=48., cy=35., fx=85., fy=85.)

    def test_lens_dimensions_and_validation(self):
        rays = lens(self.profile)
        self.assertEqual(rays.shape, (71, 97, 1, 3))
        np.testing.assert_allclose(rays[35, 48, 0], [0., 0., 1.])
        np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1., atol=1e-6)
        with self.assertRaisesRegex(ValueError, "resolution"):
            Renderer(self.model, calibration={"eye": self.profile})
        with self.assertRaises(ValueError):
            Renderer(self.model, samples=0)

    @unittest.skipUnless(LIBRARY_DIR, "Set PSR_LIBRARY_DIR to the compiled camera directory")
    def test_cached_and_uncached_frames_match_after_motion(self):
        options = dict(library_dir=LIBRARY_DIR, width=97, height=71, samples=2, rays=2)
        data = mj.MjData(self.model)
        mj.mj_forward(self.model, data)
        renderer = Renderer(self.model, **options)
        before = renderer.frame(data, "eye")
        self.assertEqual(before.shape, (71, 97, 3))
        self.assertEqual(before.dtype, np.uint8)
        self.assertGreater(before.std(), 5)
        data.qpos[0] = .48
        mj.mj_forward(self.model, data)
        expected = data.qpos.copy()
        after = renderer.frame(data, "eye")
        self.assertFalse(np.array_equal(before, after))
        uncached = Renderer(self.model, static_cache=False, **options)
        np.testing.assert_array_equal(after, uncached.frame(data, "eye"))
        calibrated = Renderer(self.model, calibration={"eye": self.profile}, **options)
        self.assertGreater(calibrated.frame(data, "eye").std(), 5)
        np.testing.assert_array_equal(data.qpos, expected)
