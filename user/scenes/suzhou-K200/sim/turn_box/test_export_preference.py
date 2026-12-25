"""K200 export policy, artifact isolation and provenance."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

from photo.engine import sha
from photo import sensors
from preferences import add_kvdb_option, auto_kvdb, wants_kvdb
from . import kvdb
from .kvdb_dataset import pack_dataset, prepare_cameras, publish


class ExportPreference(unittest.TestCase):
    def test_local_serializer_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kvdb, 'D', Path(tmp)/'sim'), \
             patch.dict(kvdb.os.environ, {}, clear=True), patch('subprocess.run') as run:
            local = Path(tmp)/'.runtime/kvdb/bin/python'
            local.parent.mkdir(parents=True)
            local.touch()
            self.assertEqual(kvdb.label_python(), str(local))
            self.assertEqual(run.call_args.args[0][0], str(local))
            kvdb.os.environ['KV_PY'] = '/other/python'
            self.assertEqual(kvdb.label_python(), '/other/python')

    def options(self, *args):
        parser = argparse.ArgumentParser()
        parser.add_argument('--verify', action='store_true')
        parser.add_argument('--data-only', action='store_true')
        add_kvdb_option(parser)
        return wants_kvdb(parser.parse_args(args))

    def test_defaults_and_overrides(self):
        self.assertTrue(auto_kvdb())
        self.assertTrue(self.options())
        self.assertTrue(self.options('--data-only'))
        self.assertFalse(self.options('--no-kvdb'))
        self.assertFalse(self.options('--verify'))
        self.assertTrue(self.options('--verify','--kvdb'))
        with patch('preferences.auto_kvdb',return_value=False):
            self.assertFalse(self.options())
            self.assertTrue(self.options('--kvdb'))

    def test_failed_or_incomplete_batch_never_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'dataset'
            for rows in ([],[dict(success=False)],[dict(success=True)]):
                with self.assertRaises(ValueError):
                    publish(root,target,rows,task='test',simulation={},inspect=None)
                self.assertFalse(target.exists())
            target.mkdir()
            with self.assertRaises(FileExistsError):
                publish(root,target,[],task='test',simulation={},inspect=None)

    def test_fisheye_reuse_requires_same_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            names = ['scene.xml','trajectory.npz','fisheye_1.mp4']
            for name in names:
                (root/name).write_bytes(name.encode())
            hashes = {name:sha(root/name) for name in names}
            with self.assertRaisesRegex(ValueError, 'Cannot verify'):
                prepare_cameras(root, False)
            (root/'fisheye_1.json').write_text(json.dumps({'sha256':hashes}))
            with self.assertRaisesRegex(ValueError, 'Stale camera'):
                prepare_cameras(root, False)
            (root/'fisheye_1.json').write_text(json.dumps(
                dict(sha256=hashes,alignment=sensors.signature('fisheye_1'))))
            self.assertEqual(prepare_cameras(root,False)['fisheye_1'],root/names[-1])
            (root/'trajectory.npz').write_bytes(b'other')
            with self.assertRaises(ValueError):
                prepare_cameras(root,False)

    def test_alignment_covers_all_observations(self):
        for key, name in kvdb.CAMERAS.items():
            self.assertEqual(sensors.signature(key)['camera'], name)
        with patch.dict(kvdb.CAMERAS, {'wrist': 'unknown'}):
            with self.assertRaisesRegex(ValueError, 'Missing visual alignment'):
                sensors.alignment()

    def test_resume_identity_includes_renderer_and_encoding_but_not_gpu_ordinal(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(kvdb.os.environ, {
                'PSR_BACKEND': 'optix', 'PSR_DEVICE': '1', 'PSR_ENCODER_THREADS': '2',
                'PSR_ENCODER': 'x264'}):
            work = Path(tmp)/'work'
            work.mkdir()
            for name in ('psr_optix.so', 'psr_optix.ptx'):
                (work/name).write_bytes(b'v1')
            with patch.object(sensors, 'SIM', Path(tmp)):
                original = sensors._implementation(False)
                kvdb.os.environ['PSR_DEVICE'] = '7'
                self.assertEqual(original, sensors._implementation(False))
                (work/'psr_optix.ptx').write_bytes(b'updated')
                self.assertNotEqual(original, sensors._implementation(False))
            with patch.object(sensors, '_implementation', return_value=original):
                before = sensors.signature('top')
                kvdb.os.environ['PSR_ENCODER_THREADS'] = '1'
                self.assertNotEqual(before, sensors.signature('top'))

    def test_transport_zip_keeps_dataset_directory_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / 'marvin_sample_kvdb'
            (dataset/'model').mkdir(parents=True)
            (dataset/'model/robot.urdf').write_bytes(b'robot')
            (dataset/'data.kvdb').write_bytes(b'video')
            with ZipFile(pack_dataset(dataset, root)) as archive:
                self.assertEqual(archive.read('marvin_sample_kvdb/model/robot.urdf'), b'robot')
                self.assertEqual(archive.read('marvin_sample_kvdb/data.kvdb'), b'video')
            with self.assertRaises(FileExistsError):
                pack_dataset(dataset, root)
