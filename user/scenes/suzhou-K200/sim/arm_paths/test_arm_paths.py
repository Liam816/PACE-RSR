"""Unit and end-to-end checks for independent 3D rollout visualization."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image

from preferences import (add_arm_paths_option, add_kvdb_option, wants_arm_paths,
                         wants_kvdb, write_arm_paths)
from . import color, measure, PALETTE, POINTS, TOLERANCE_MM, world_positions


def options(*args):
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    add_arm_paths_option(parser)
    add_kvdb_option(parser)
    return parser.parse_args(args)


def fixture():
    """Two lightweight 7R chains with TCP offsets. No external mesh dependencies."""
    bodies = ''
    for s in 'LR':
        for j in range(1, 8):
            bodies += (f'<body pos=".05 0 0"><joint name="Joint{j}_{s}"/>'
                       '<geom type="sphere" size=".01"/>')
        bodies += f'<body name="TCP_Link_{s}" pos=".05 0 0"/>' + '</body>'*7
    xml = '<mujoco><worldbody>' + bodies + '</worldbody></mujoco>'
    t = np.arange(247) / 1000
    q = np.zeros((len(t), 14))
    q[:, 0], q[:, 7] = np.sin(18*t), np.cos(10*t)
    return xml, dict(time=t, qpos=q, pads=np.zeros((len(q), 2, 3)))


class ArmPaths(unittest.TestCase):
    def test_independent_preferences(self):
        self.assertTrue(wants_arm_paths(options()))
        self.assertTrue(wants_arm_paths(options('--no-kvdb')))
        self.assertTrue(wants_kvdb(options('--no-arm-paths')))
        self.assertFalse(wants_arm_paths(options('--no-arm-paths')))
        self.assertFalse(wants_arm_paths(options('--verify')))
        self.assertTrue(wants_arm_paths(options('--verify', '--arm-paths')))
        with patch('preferences._rollout_flag', return_value=False):
            self.assertFalse(wants_arm_paths(options()))
            self.assertTrue(wants_arm_paths(options('--arm-paths')))

    def test_full_clock_and_error_bound(self):
        xml, data = fixture()
        model = mj.MjModel.from_xml_string(xml)
        xyz = world_positions(model, data['qpos'], data['pads'])
        np.testing.assert_allclose(xyz[0, 0, 0], [.40, 0, 0])
        np.testing.assert_allclose(xyz[:, 1, 0, 1], .35*np.sin(data['qpos'][:, 7]))
        np.testing.assert_allclose(xyz[:, :, 1], data['pads'])
        np.testing.assert_allclose(xyz[:, :, 2, 0], .05)
        result = measure(model, data, dict(seed=1), 1)
        self.assertAlmostEqual(result['length_m'][0][0],
                               np.linalg.norm(np.diff(xyz[:, 0, 0], axis=0), axis=1).sum(), places=5)
        frames = np.asarray(result['frames'])
        self.assertEqual(frames[0, 0], 0)
        self.assertEqual(frames[-1, 0], len(xyz)-1)
        self.assertLess(len(frames), len(xyz))
        reconstructed = np.column_stack([np.interp(np.arange(len(xyz)), frames[:, 0], y)
                                         for y in frames[:, 1:].T])
        error = np.linalg.norm(reconstructed.reshape(xyz.shape)/10 - 1000*xyz, axis=-1).max()
        self.assertLessEqual(error, TOLERANCE_MM)
        self.assertAlmostEqual(error, result['max_error_mm'])

    def test_eleven_episodes_and_failed_attempt(self):
        self.assertEqual(len(set(PALETTE)), 10)
        self.assertEqual(color(21), color(1))
        xml, data = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(seed=i, success=bool(i)) for i in range(11)]
            for i, info in enumerate(rows, 1):
                folder = root / f'{i:02}'
                folder.mkdir()
                (folder/'scene.xml').write_text(xml)
                (folder/'summary.json').write_text(json.dumps(info))
                n = len(data['qpos']) if info['success'] else 1
                np.savez(folder/'trajectory.npz', **{k: a[:n] for k, a in data.items()})
            (root/'batch.json').write_text(json.dumps(dict(trials=rows)))
            write_arm_paths(options('--no-arm-paths'), root)
            self.assertFalse((root/'arm-paths.html').exists())
            write_arm_paths(options('--no-kvdb'), root)
            with Image.open(root/'arm-paths.png') as image:
                image.verify()
            html = (root/'arm-paths.html').read_text()
            payload = json.loads(html.split('id="data">')[1].split('</script>')[0])
            self.assertEqual(payload['points'], list(POINTS))
            episodes = payload['episodes']
            self.assertEqual(len(episodes), 11)
            self.assertFalse(episodes[0]['success'])
            self.assertEqual(episodes[0]['samples'], 1)
            self.assertEqual([row['color'] for row in episodes], [*PALETTE, PALETTE[0]])
