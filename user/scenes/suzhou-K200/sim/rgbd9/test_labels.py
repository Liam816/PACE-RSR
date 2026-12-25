"""Isolated camera checks for all nine label annotations, independent of rollouts."""
import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from build import TABLE
from preferences import final_alignment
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
                def shifted(dy, da):
                    angle = labels.panels.YAW[face]+da
                    sample = q.copy()
                    sample[-6] = labels.center_y(i, x, angle, face) + dy
                    sample[-4] = np.cos(np.radians(angle/2))
                    sample[-1] = np.sin(np.radians(angle/2))
                    return sample

                states = [q, wrong_face, shifted(.04, .2), shifted(.05, 5.),
                          shifted(-.051, .2), shifted(0., -5.1)]
                cam = ScanCamera(np.repeat(states, 3, axis=0), path)
                labels._check_model(i, cam.m, face)
                samples = []
                for frame in range(1, 3*len(states), 3):
                    rgb, _ = cam.image(frame)
                    samples.append(labels.measure(i, cam.m, cam.d, rgb, face))
                    if frame == 1:
                        # Keep the projected geometry, remove the printed region.
                        blank = rgb.copy()
                        cv2.fillConvexPoly(blank, np.rint(samples[0]['label_quad_px']).astype('i'),
                                           (190, 190, 190))
                        no_print = labels.measure(i, cam.m, cam.d, blank, face)
                        self.assertFalse(no_print['accepted'])
                target, hidden, offset, boundary, outside, skewed = samples
                self.assertTrue(target['accepted'])
                self.assertLess(abs(target['center_error_px']), .001)
                self.assertEqual(target['visible'], 1.)
                self.assertFalse(hidden['accepted'])
                self.assertEqual(hidden['visible'], 0.)
                self.assertTrue(offset['accepted'])
                self.assertGreater(abs(offset['center_error_px']), 10.)
                self.assertFalse(labels._accepted(offset, {}))
                self.assertAlmostEqual(boundary['center_error_mm'], 50.)
                self.assertAlmostEqual(boundary['yaw_error_deg'], 5.)
                self.assertTrue(boundary['accepted'])
                self.assertFalse(outside['accepted'])
                self.assertFalse(skewed['accepted'])
                self.assertFalse(labels._accepted(dict(target, visible=.69), None))
                del cam

    def test_cached_label_policy_and_source(self):
        snapshot = final_alignment().snapshot()
        ev = dict(final_alignment=snapshot, lock_i=900, return_start_i=1020)
        row = dict(scan={'index':1}, label={'face':'+Y'}, label_face='+Y', events=ev)
        sample = dict(center_error_mm=40., yaw_error_deg=-4., in_frame=True, visible=.9,
                      label_area_px2=250, paper=.5, contrast=25., ncc=.8, accepted=True)
        report = dict(final_alignment=snapshot, index=1, target=row['label'], evidence='head.mp4',
                      lock_tick=900, return_start_tick=1020, passed=True,
                      accepted_frames=6, rows=[sample]*6)
        self.assertTrue(labels.verified(report, row, video=True))
        self.assertFalse(labels.verified(report, row))
        self.assertFalse(labels.verified(dict(report, final_alignment={}), row, video=True))
        self.assertFalse(labels.verified(dict(report, target={'face':'-Y'}), row, video=True))
        sample['center_error_mm'] = 51.
        self.assertFalse(labels.verified(report, row, video=True))


if __name__ == '__main__':
    unittest.main()
