import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from foundation.settings import resolve


class RuntimeSettings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_precedence(self):
        (self.root / "runtime.local.json").write_text(json.dumps(
            {"devices": [4, 2], "backend": "auto", "encoder_threads": 2, "memory_limit": .7}))
        opts = resolve(self.root, environ={"PSR_BACKEND": "optix", "PSR_ENCODER_THREADS": "1"},
                       backend="embree")
        self.assertEqual(opts["PSR_DEVICES"], "4,2")
        self.assertEqual(opts["PSR_ENCODER_THREADS"], "1")
        self.assertEqual(opts["PSR_MEMORY_LIMIT"], "0.7")
        self.assertEqual(opts["PSR_BACKEND"], "embree")

    @patch("sys.platform", "linux")
    def test_auto_never_takes_unrequested_gpu(self):
        work = self.root / "sim/work"
        work.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "build-optix"):
            resolve(self.root, backend="optix", environ={})
        for name in ("psr_optix.so", "psr_optix.ptx"):
            (work / name).touch()
        self.assertEqual(resolve(self.root, environ={})["PSR_BACKEND"], "embree")
        env = resolve(self.root, devices="7,0", environ={})
        self.assertEqual(env["PSR_DEVICE"], "7")
        self.assertEqual(env["PSR_BACKEND"], "optix")

    @patch("sys.platform", "darwin")
    def test_desktop_defaults(self):
        env = resolve(self.root, environ={})
        self.assertEqual(env["PSR_CPU_LIMIT"], "0.7")
        self.assertEqual(env["PSR_MEMORY_LIMIT"], "0.7")
        with self.assertRaisesRegex(ValueError, "Linux"):
            resolve(self.root, backend="optix", environ={})

    def test_reject_ambiguous_configuration(self):
        for bad in ({"devices": [0, 0]}, {"devices": [-1]}, {"cpu_limit": 70},
                    {"render_workers": 0}, {"backend": "gpu"}, {"other": 1}):
            (self.root / "runtime.local.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                resolve(self.root, environ={})
