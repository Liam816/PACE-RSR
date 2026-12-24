"""Isolated camera checks for all nine label annotations, independent of rollouts."""
import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from build import TABLE
from turn_box import scene
from . import assets, labels
from .align import PROFILE
from .render import ScanCamera


class ScannedLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PROFILE.exists() or not (assets.folder(9)/'meta.json').exists():
            raise unittest.SkipTest('Prepare RGB-D scans and the calibrated head camera first')
        cls.work = assets.SIM/'work/rgbd9-full'
        cls.work.mkdir(parents=True, exist_ok=True)

    def test_four_panel_coordinates(self):
        for i in range(1, 10):
            for face in ('+X', '-X', '+Y', '-Y'):
                with self.subTest(index=i, face=face):
                    n = np.asarray(labels.normal(face))
                    points = labels.points(i, face)
                    self.assertEqual(points.shape, (39, 3))
                    np.testing.assert_allclose(points @ n, assets.half(i) @ abs(n), atol=.009)
                    q = labels.quad(i, face)
                    src = np.asarray(labels.QUADS[i-1])
                    np.testing.assert_array_equal(q-q[0],src-src[0])
        with self.assertRaises(ValueError):
            labels.quad(1, '+Z')

    def test_measured_labels_and_negative_controls(self):
        # These fixtures are only camera tests. No rollout or controller
        # consumes these prescribed poses, and no fixture is archived.
        variants = [(i, '+Y') for i in range(1,10)] + [(1,'+X'), (7,'-Y'), (8,'-X')]
        for i, face in variants:
            with self.subTest(index=i, face=face), tempfile.TemporaryDirectory(dir=self.work) as work:
                root = scene.calibrated_scene()
                half = assets.apply(root, i)
                labels.apply(root, i, face)
                root.find('compiler').set('assetdir', str(assets.SIM)+'/')
                path = Path(work)/'scene.xml'
                ET.ElementTree(root).write(path, encoding='unicode')
                q = np.fromstring(root.find('keyframe/key').get('qpos'), sep=' ')
                a, x = labels.panels.YAW[face]+.2, 1.30
                sine, cosine = np.sin(np.radians(a/2)), np.cos(np.radians(a/2))
                q[-7:] = [x, labels.center_y(i, x, a, face), TABLE+half[2], cosine, 0, 0, sine]
                wrong_face = q.copy()
                wrong_face[-4:] = [-sine, 0, 0, cosine]
                offset = q.copy()
                offset[-6] += .04
                cam = ScanCamera(np.repeat([q, wrong_face, offset], 3, axis=0), path)
                labels._check_model(i, cam.m, face)
                samples = []
                for frame in (1, 4, 7):
                    rgb, _ = cam.image(frame)
                    samples.append(labels.measure(i, cam.m, cam.d, rgb, face))
                    if frame == 1:
                        # Keep the projected geometry, remove the printed region.
                        blank = rgb.copy()
                        cv2.fillConvexPoly(blank, np.rint(samples[0]['label_quad_px']).astype('i'),
                                           (190, 190, 190))
                        no_print = labels.measure(i, cam.m, cam.d, blank, face)
                        self.assertFalse(no_print['accepted'])
                target, hidden, shifted = samples
                self.assertTrue(target['accepted'])
                self.assertLess(abs(target['center_error_px']), .001)
                self.assertEqual(target['visible'], 1.)
                self.assertFalse(hidden['accepted'])
                self.assertEqual(hidden['visible'], 0.)
                self.assertFalse(shifted['accepted'])
                self.assertGreater(abs(shifted['center_error_px']), 10.)
                del cam


if __name__ == '__main__':
    unittest.main()
