import unittest
from importlib.util import find_spec

from foundation.datasets import sample_steps


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class SampleClock(unittest.TestCase):
    def test_non_integer_stride(self):
        import numpy as np
        ticks = sample_steps(np.arange(1001) / 1000, physics_hz=1000, fps=30)
        self.assertEqual(len(ticks), 30)
        self.assertEqual(list(ticks[:4]), [0, 33, 66, 100])
        self.assertEqual(ticks[-1], 966)

    def test_reject_invalid_steps(self):
        for time in ([], [1], [0, .02], [0, .001, .001], [0, float("nan")]):
            with self.assertRaises(ValueError):
                sample_steps(time, physics_hz=1000, fps=30)
