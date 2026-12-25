"""Platform selection, relocatable builds and scene isolation without a real GPU."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from foundation.runtime import ffmpeg_dir, linux, native, native_library


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="PSR 测试 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_native_platform_contract(self):
        for platform, target, embree, loader, linker in (
            ("darwin", "camera.dylib", "libembree3.dylib", "@loader_path", "-lembree3"),
            ("linux", "camera.so", "libembree3.so", "$ORIGIN", "-l:libembree3.so"),
        ):
            with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                lib = self.root / platform
                header = lib / "include/embree3/rtcore.h"
                header.parent.mkdir(parents=True)
                header.touch()
                (lib / embree).touch()
                out = self.root / "sim/work"
                self.assertEqual(native_library(out, "camera"), out / target)
                flags = native.embree_flags(lib, out)
                self.assertIn(linker, flags)
                self.assertIn(f"-Wl,-rpath,{loader}/../../{platform}", flags)
                with self.assertRaises(ValueError):
                    native_library(out, "../escape")
        with patch.object(sys, "platform", "unknown"), self.assertRaises(RuntimeError):
            native_library(self.root, "camera")

    def test_failed_rebuild_preserves_last_working_binary(self):
        target = native_library(self.root, "camera-wrist")
        target.write_bytes(b"last good build")
        with patch.object(native, "embree_root"), patch.object(native, "embree_flags", return_value=[]), \
                patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "c++")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                native.compile_library(self.root / "camera.cpp", self.root, "camera-wrist", wrist=True)
            self.assertIn("-DPSR_WRIST", run.call_args.args[0])
        self.assertEqual(target.read_bytes(), b"last good build")

    def test_linux_host_tools(self):
        tools = self.root / "host tools"
        tools.mkdir()
        for name in ("ffmpeg", "ffprobe"):
            script = tools / name
            script.write_text("#!/bin/sh\necho ' V..... libx264 H.264'\n")
            script.chmod(0o755)
        with patch.dict(os.environ, PSR_FFMPEG_DIR=str(tools)):
            self.assertEqual(ffmpeg_dir(self.root), tools)
            linux.video_tools(self.root)
            linux.video_tools(self.root)
            (tools / "ffmpeg").write_text("#!/bin/sh\necho 'no h264'\n")
            with self.assertRaisesRegex(RuntimeError, "libx264"):
                linux.video_tools(self.root)
        with patch.dict(os.environ, PSR_FFMPEG_DIR=""):
            self.assertEqual((ffmpeg_dir(self.root) / "ffprobe").resolve(), tools / "ffprobe")

    def test_offline_install_is_hash_locked_and_reusable(self):
        lock = self.root / "requirements.lock"
        lock.write_text("# test fixture\n")
        venv = self.root / ".venv"
        (self.root / ".runtime").mkdir()

        def simulate(command, **kwargs):
            if "venv" in command:
                (venv / "bin").mkdir(parents=True)
                (venv / "bin/python").touch()

        with patch.dict(os.environ, PSR_WHEELHOUSE=str(self.root)), \
                patch.object(subprocess, "run", side_effect=simulate) as run, \
                patch.object(subprocess, "check_output", return_value=str(venv)):
            linux.environment(self.root, venv, lock, expose_framework=True)
            pip = run.call_args_list[1].args[0]
            for option in ("--no-index", "--require-hashes", "--only-binary=:all:", str(self.root)):
                self.assertIn(option, pip)
            self.assertEqual((venv / "pace_rsr.pth").read_text().strip(), str(linux.RUNTIME.parents[1]))
            run.reset_mock()
            linux.environment(self.root, venv, lock, expose_framework=True)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][-1], "check")

    def test_shell_isolates_python_and_preserves_resource_settings(self):
        script = '. "$1"; psr_activate_scene; printf "%s\\n" "$PATH" "${PYTHONPATH:-}" "$PSR_RENDER_THREADS" "$PSR_ENCODER_THREADS"'
        env = dict(os.environ, PYTHONPATH="/external", PSR_FFMPEG_DIR="/usr/bin",
                   PSR_RENDER_THREADS="2", PSR_ENCODER_THREADS="1")
        result = subprocess.check_output(["sh", "-ec", script, "sh", linux.RUNTIME / "environment.sh"],
                                         cwd=self.root, env=env, text=True).splitlines()
        self.assertEqual(result[0].split(":")[0], str(self.root / ".venv/bin"))
        self.assertEqual(result[1:], ["", "2", "1"])


if __name__ == "__main__":
    unittest.main()
