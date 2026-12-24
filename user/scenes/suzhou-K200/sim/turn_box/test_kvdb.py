"""Marvin export invariants. These tests use only the simulator environment."""
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from build import AJ, D, DT
from .kvdb import pack, sample_steps, telemetry
from .scene import HOME, calibrated_scene, compile_scene


class MarvinExport(unittest.TestCase):
    def test_sensor_ticks(self):
        ticks = sample_steps(np.arange(48261) * DT)
        self.assertEqual(len(ticks), 1448)
        np.testing.assert_array_equal(ticks[:5], [0, 33, 66, 100, 133])
        np.testing.assert_array_equal(ticks[(ticks >= 12240) & (ticks < 18840)], ticks[368:566])
        with self.assertRaises(ValueError):
            sample_steps(np.delete(np.arange(101) * DT, 34))

    def test_controls_and_poses(self):
        with tempfile.NamedTemporaryFile(dir=D, suffix=".xml") as tmp:
            model = compile_scene(calibrated_scene(), tmp.name)
        ticks = sample_steps(np.arange(201) * DT)
        qpos = np.tile(model.key_qpos[0], (len(ticks), 1))
        ctrl = np.tile(HOME, (201, 1))
        ctrl[34:, 11] -= .1
        valves = np.zeros((201, 2), bool)
        valves[1:10, 0] = True   # An entire pulse between image frames still sets validity.
        valves[34:100, 1] = True
        source = dict(ctrl=ctrl, valves=valves, return_start_i=133)
        c = telemetry(model, source, ticks, qpos)
        self.assertEqual(len(c), 29)
        for prefix, values in (("", qpos[:, AJ]), ("act_", ctrl[ticks])):
            np.testing.assert_array_equal(c[prefix + "joint_state"],
                                          np.rad2deg(values.astype("f4").astype("f8")))
        np.testing.assert_array_equal(c["action.source_kind"], [1, 1, 0, 1, 2, 2])
        np.testing.assert_array_equal(c["action.source_seq"], ticks + 1)
        np.testing.assert_array_equal(c["action.suction_valid"][:, 0], [0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(c["action.suction_valid"][:, 1], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(c["observation.suction_valid"], 1)
        for key in ("eef_state", "eef_action"):
            self.assertEqual(c[key].shape, (len(ticks), 20))
            self.assertEqual(c[key].dtype, np.float32)
            np.testing.assert_array_equal(c[key][:, [9, 19]], valves[ticks])
        np.testing.assert_array_equal(c["left_rot"], c["act_left_rot"])
        self.assertFalse(np.allclose(c["right_rot"], c["act_right_rot"]))

    def test_video_offsets(self):
        stream = b'{"streams":[{"codec_name":"h264","pix_fmt":"yuv420p","width":640,"height":480,"avg_frame_rate":"30/1","nb_read_frames":"1"}]}'
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.check_output", return_value=stream):
            path = Path(tmp)
            (path / "top.mp4").write_bytes(b"head")
            (path / "fisheye_1.mp4").write_bytes(b"lens")
            pack(path, path, 1)
            lines = (path / "data.kvdb.cache").read_text().splitlines()
            self.assertEqual(lines, ["top/0000,16,4", "fisheye_1/0000,50,4"])
            raw = (path / "data.kvdb").read_bytes()
            for line, payload in zip(lines, (b"head", b"lens"), strict=True):
                key, offset, length = line.split(",")
                i = int(offset)
                self.assertEqual(raw[i-len(key):i], key.encode())
                self.assertEqual(raw[i:i+12], struct.pack("<Q", int(length)) + payload)
            with self.assertRaises(ValueError):
                pack(path, Path(tempfile.mkdtemp(dir=tmp)), 2)


if __name__ == "__main__":
    unittest.main()
