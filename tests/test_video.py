"""H.264 option, affinity and capability checks. No runtime or GPU required."""

import json
import os
import subprocess
import unittest
from unittest.mock import patch

from foundation import video


class TestEncoders(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for key in list(os.environ):
            if key.startswith("PSR_"):
                del os.environ[key]
        video._check_nvenc.cache_clear()
        self.addCleanup(video._check_nvenc.cache_clear)

    def test_software_codec_and_thread_override(self):
        with patch.object(video.subprocess, "run", side_effect=AssertionError):
            args = video.encoder_args(crf=18, threads=1, preset="veryfast")
            self.assertIn("libx264", args)
            self.assertEqual(args[args.index("-threads") + 1], "1")
            self.assertEqual(args[args.index("-crf") + 1], "18")
            self.assertEqual(args[args.index("-preset") + 1], "veryfast")
            self.assertNotIn("-gpu", args)
            os.environ["PSR_ENCODER_THREADS"] = "2"
            self.assertEqual(video.encoder_signature()["threads"], 2)
            args = video.encoder_args(crf=12, threads=3)
            for key in ("-filter_threads", "-threads"):
                self.assertEqual(args[args.index(key) + 1], "2")
            with patch.object(video.subprocess, "Popen") as popen:
                video.video("sensor.mp4")
                self.assertIn("libx264", popen.call_args.args[0])

    def test_nvenc_with_logical_cuda_ordinals(self):
        os.environ.update(PSR_ENCODER="nvenc", PSR_DEVICES="1,0", CUDA_VISIBLE_DEVICES="GPU-a,GPU-b")
        signature = video.encoder_signature()
        self.assertEqual(signature, json.loads(json.dumps(signature)))
        with patch.object(
            video.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
        ) as probe:
            for _ in range(2):
                args = video.encoder_args("/opt/ffmpeg", crf=12, threads=2)
                self.assertIn("h264_nvenc", args)
                self.assertEqual(args[args.index("-gpu") + 1], "1")
                self.assertEqual(args[args.index("-cq") + 1], "12")
                self.assertNotIn("-crf", args)
            self.assertEqual(probe.call_count, 1)
            command = probe.call_args.args[0]
            self.assertEqual(command[0], "/opt/ffmpeg")
            self.assertEqual(command[command.index("-gpu") + 1], "1")
            os.environ["PSR_DEVICE"] = "0"
            self.assertEqual(video.encoder_signature(), signature)
            args = video.encoder_args("/opt/ffmpeg", crf=18, threads=1)
            self.assertEqual(args[args.index("-gpu") + 1], "0")
            self.assertEqual(probe.call_count, 2)
            os.environ["PSR_DEVICE"] = "4"
            with self.assertRaisesRegex(ValueError, "PSR_DEVICE"):
                video.encoder_args(crf=12, threads=2)
            self.assertEqual(probe.call_count, 2)

    def test_nvenc_requires_working_driver_and_ffmpeg(self):
        os.environ["PSR_ENCODER"] = "nvenc"
        missing = subprocess.CompletedProcess([], 1, stderr=b"Unknown encoder h264_nvenc")
        with patch.object(video.subprocess, "run", side_effect=[missing, FileNotFoundError()]):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "PSR_ENCODER=nvenc"):
                    video.encoder_args(crf=12, threads=1)

    def test_invalid_configuration(self):
        for value in ("-1", "0", "257", "auto"):
            os.environ["PSR_ENCODER_THREADS"] = value
            with self.assertRaisesRegex(ValueError, "PSR_ENCODER_THREADS"):
                video.encoder_signature()
        os.environ["PSR_ENCODER"] = "unknown"
        with self.assertRaisesRegex(ValueError, "PSR_ENCODER"):
            video.encoder_signature()


if __name__ == "__main__":
    unittest.main()
