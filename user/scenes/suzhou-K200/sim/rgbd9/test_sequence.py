"""Check the actual near panel and the commanded action sequence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from .sequence import distribution, footprint, preview, SEAM
from .full import sample
from . import assets, infeed, turns


class InitialPoses(unittest.TestCase):
    def test_reference_sources_available_without_work_cache(self):
        self.assertTrue(assets.DELIVERY.is_relative_to(assets.SIM.parent))
        for ident in assets.IDS:
            source = assets.DELIVERY / ident
            self.assertTrue((source / f'{ident}_精细建模.glb').is_file())
            sizes = json.loads((source / '尺寸.json').read_text())
            h = assets._collision(source / f'{ident}_多帧贴图_碰撞.obj')
            np.testing.assert_allclose(2*h, sizes['body_length_depth_height_m'], atol=6e-7)

    def test_preview_matches_motion_sampler(self):
        if not all(assets.available(i) for i in range(1, 10)):
            self.skipTest('Run rgbd9 --layout-only to convert the scans')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'sample'
            preview(root, 2468)
            saved = json.loads((root/'layout.json').read_text())
            self.assertTrue(saved['distribution']['passed'])
            self.assertEqual(len(saved['episodes']), 9)
            for i, row in enumerate(saved['episodes'], 1):
                p = sample(i, 2468)
                self.assertEqual(row['start_xy_yaw'], [p.x, p.y, p.phi])
                self.assertEqual(row['label_face'], turns.FACES[i-1])
            with Image.open(root/'positions.png') as image:
                image.verify()
            self.assertFalse((root/'batch.json').exists())

    def test_roller_requires_complete_footprint(self):
        with patch.object(assets, 'half', return_value=(.22, .15, .16)):
            self.assertLess(footprint(1,[1.37, SEAM-.18, 0])[:,1].max(), SEAM)
            self.assertGreater(footprint(1,[1.37, SEAM-.18, 90])[:,1].max(), SEAM)

    def test_front_panel_geometry(self):
        with patch.object(assets, 'half', return_value=(.22, .15, .16)):
            for angle in (-120.,-90.,-60.):
                pose = (1.31, SEAM-.43, angle)
                expected = sorted(footprint(1,pose)[1:3,1]-SEAM)
                np.testing.assert_allclose(infeed.panel_limits(1,*pose[1:]),expected)
            # The centre is outside but both endpoints are within the red band.
            lo, hi = infeed.panel_limits(1, SEAM-.43, -90)
            self.assertAlmostEqual(lo, -.21)
            self.assertAlmostEqual(hi, -.21)
            # The midpoint is legal here, but a tilted corner is too far.
            lo, hi = infeed.panel_limits(1, SEAM+.064, -60)
            self.assertLess((hi+lo)/2, .3)
            self.assertGreater(hi, .3)

    def test_seam_only_and_repeated_starts_fail_legacy(self):
        rows = [dict(index=i, start_xy_yaw=(1.35+i*.005,-.48+i*.02,-70),
                     initial_surface='straddling') for i in range(1,10)]
        self.assertFalse(distribution(rows,legacy=True)['passed'])
        rows[0]['initial_surface']=rows[1]['initial_surface']='roller'
        self.assertTrue(distribution(rows,legacy=True)['passed'])
        rows[2]['start_xy_yaw']=rows[3]['start_xy_yaw']
        self.assertFalse(distribution(rows,legacy=True)['passed'])

    def test_seeded_placement(self):
        if not (assets.folder(9)/'meta.json').exists():
            self.skipTest('Prepare RGB-D assets first')
        rows=[]
        for i in range(1,10):
            p = sample(i,2468)
            self.assertEqual(p,sample(i,2468))
            self.assertNotEqual(p.y,sample(i,2469).y)
            pose = [p.x,p.y,p.phi]
            surface = 'roller' if footprint(i,pose)[:,1].max()<=SEAM else 'straddling'
            rows.append(dict(index=i, start_xy_yaw=pose, initial_surface=surface,
                             label_face=turns.FACES[i-1]))
        result=distribution(rows)
        self.assertTrue(result['passed'])
        self.assertEqual(set(result['groups'].values()),{3})
        self.assertEqual(result['roller_only'],[1,2,3])
        # A tilted edge spanning the seam cannot stand in for starts
        # with their front panel centres on opposite sides.
        one_side = []
        for i, row in enumerate(rows, 1):
            x, _, phi = row['start_xy_yaw']
            y = SEAM + .01 + assets.half(i)[0]*np.sin(np.radians(phi))
            one_side.append(dict(row, start_xy_yaw=[x, y, phi]))
        self.assertFalse(distribution(one_side)['checks']['both_sides'])
        self.assertFalse(distribution([dict(r,label_face='+Y') for r in rows])['passed'])
        rows[1]['start_xy_yaw'][2] = -59.99
        self.assertFalse(distribution(rows)['checks']['yaw_limit'])
        rows[1]['start_xy_yaw'][1] = SEAM
        self.assertFalse(distribution(rows)['checks']['within_band'])

    def test_contact_order(self):
        order=turns.stages(dict(square_i=52440,push_i=31040))
        self.assertEqual(order,[('push_i',0),('square_i',1)])
        self.assertEqual(turns.stages(dict(square_i=99000,repush_i=84000,relay_i=59000,
                                          push_i=31000,corner_i=45000))[-3:],
                         [('relay_i',1),('repush_i',0),('square_i',1)])
