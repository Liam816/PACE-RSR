"""Multi-episode sampling and verified camera records."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from photo.engine import sha
from .collect_set import plan
from .kvdb import CAMERAS, pack_streams
from .kvdb_dataset import verify_cache


class DatasetTests(unittest.TestCase):
    def test_balanced_40(self):
        cases=plan(2026122400,20261224,40)
        self.assertEqual(cases,plan(2026122400,20261224,40))
        self.assertEqual([r['slot'] for r in cases],list(range(1,41)))
        self.assertEqual(len({r['seed'] for r in cases}),40)
        grips=[r['setup']['grip'] for r in cases]
        self.assertEqual(sum(g.endswith('Y') for g in grips),18)
        self.assertEqual(set(grips[-4:]),{'-X','+X','-Y','+Y'})
        self.assertEqual(sum(r['setup']['label'][1]==r['setup']['grip'][1] for r in cases),9)
        self.assertTrue(all(r['setup']['label']!=r['setup']['grip'] for r in cases))

    def test_multi_episode_offsets_and_corruption(self):
        stream=b'{"streams":[{"codec_name":"h264","pix_fmt":"yuv420p","width":640,"height":480,"avg_frame_rate":"30/1","nb_read_frames":"4"}]}'
        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.check_output',return_value=stream):
            folder=Path(tmp)
            episodes,metadata=[],[]
            for j in range(3):
                paths={key:folder/f'{key}_{j}.mp4' for key in CAMERAS}
                for path in paths.values():
                    path.write_bytes(path.name.encode())
                episodes.append((paths,4))
                metadata.append(dict(camera_sha256={k:sha(v) for k,v in paths.items()}))
            pack_streams(folder,episodes)
            verify_cache(folder,metadata)
            keys=[r.split(',')[0] for r in (folder/'data.kvdb.cache').read_text().splitlines()]
            self.assertEqual(keys,[f'{k}/{i:04}' for i in range(3) for k in CAMERAS])
            with (folder/'data.kvdb').open('r+b') as fp:
                fp.seek(-1,2)
                fp.write(b'!')
            with self.assertRaisesRegex(ValueError,'Video mismatch'):
                verify_cache(folder,metadata)
