"""Read the large-batch label format in a clean Marvin Python process."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .kvdb import label_python

# No simulation modules or paths on the reader side. Check both the published
# loading idiom and the concrete types produced by the original small writer.
READ = """
from pathlib import Path
import pickle
import sys
import lz4.frame
import numpy as np
import pyarrow as pa

def load(name):
    raw = lz4.frame.decompress(Path(name).read_bytes())
    assert raw.startswith(b'\\x80\\x05')
    return pickle.loads(raw)

actual, expected = map(load, sys.argv[1:])
assert type(actual) is list and len(actual) == len(expected) == 200
for index, (item, reference) in enumerate(zip(actual, expected, strict=True)):
    assert type(item) is dict and list(item) == list(reference)
    assert item['is_success'] is True
    assert type(item['index']) is list and item['index'] == reference['index']
    assert all(type(v) is pa.Int64Scalar for v in item['index'])
    assert type(item['pose']) is list
    assert item['pose'][0]['joint_state'][0] == index
    for pose, old in zip(item['pose'], reference['pose'], strict=True):
        assert type(pose) is dict and list(pose) == list(old)
        for field, value in pose.items():
            assert type(value) is type(old[field])
            np.testing.assert_array_equal(value, old[field], strict=True)
"""


class LabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.python = label_python()
        cls.script = Path(__file__).with_name("kvdb_labels.py")

    def test_default_large_batch_matches_original_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in reversed(range(200)):
                n = i % 3 + 1
                np.savez(
                    root / f"{i:04}.npz",
                    joint_state=np.full((n, 14), i, dtype="f8"),
                    eef_state=np.arange(n * 20, dtype="f4").reshape(n, 20),
                    **{
                        "action.selected": np.ones(n, dtype=bool),
                        "observation.suction": np.zeros((n, 2), dtype="u1"),
                        "episode.success": np.ones(n, dtype="i8"),
                    },
                )
            old, new = root / "old.pkl", root / "label.pkl"
            subprocess.run(
                [self.python, "-I", self.script, root, old, "--no-streaming"], check=True
            )
            subprocess.run([self.python, "-I", self.script, root, new], check=True)
            subprocess.run([self.python, "-I", "-c", READ, new, old], check=True)

    def test_rejects_failed_and_truncated_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for flags, message in [([1, 0], "unsuccessful"), ([1], "Inconsistent column")]:
                np.savez(
                    root / "0000.npz",
                    joint_state=np.ones((2, 14)),
                    **{"episode.success": np.array(flags)},
                )
                result = subprocess.run(
                    [self.python, "-I", self.script, root, root / "label.pkl", "--streaming"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
