"""Build tiny, independent Git fixtures and verify deployable archive contents."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest

from scripts.pack_scene import package


class PackSceneTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="PSR pack 测试 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "portable scene.tar.gz"
        self.scene = "user/scenes/demo"
        self.asset = "sim/results/recording/head.mp4"
        self.data = b"pinned reference"
        self.config = f"{self.scene}/config/portable-inputs.json"
        self.tracked = {
            "psr", "templates/mjcf/run.sh", "tests/test_demo.py", "scripts/tool.py",
            "foundation/runtime/requirements-linux-x86_64.lock",
            f"{self.scene}/scene.json", self.config, f"{self.scene}/config/reference.json",
            f"{self.scene}/data/源 文件.npz", f"{self.scene}/sim/vendor/viewer.bundle.js",
        }
        self.excluded = {
            "foundation/runtime/vendor/wheels/macos-arm64/tool.whl",
            "foundation/runtime/vendor/runtime/ffmpeg-macos-arm64.tar.gz",
            f"{self.scene}/vendor/runtime/head-macos-arm64.dylib",
            f"{self.scene}/sim/results/past.mp4", f"{self.scene}/sim/work/old.so",
            f"{self.scene}/.venv/bin/python", f"{self.scene}/.runtime/log",
        }
        for name in self.tracked | self.excluded:
            self.write(name, b"committed")
        (self.root / "psr").chmod(0o755)
        self.write(self.config, json.dumps({"reference_group": "demo", "files": [
            self.asset, "sim/work/metadata.json"]}).encode())
        self.write(f"{self.scene}/config/reference.json", json.dumps(
            {"demo": {"head.mp4": hashlib.sha256(self.data).hexdigest()}}).encode())
        self.git("init", "-q")
        self.commit()
        self.write("psr", b"dirty")
        self.write(f"{self.scene}/{self.asset}", self.data)
        self.write(f"{self.scene}/sim/work/metadata.json", b"{}")

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                                        "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null",
                                        *args], cwd=self.root, text=True).strip()

    def commit(self):
        self.git("add", "-f", ".")
        self.git("commit", "-qm", "test fixture")

    def test_committed_snapshot_excludes_vendor_and_history(self):
        report = package(self.root, output=self.output)
        self.assertEqual(report["commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(report["references"], {})
        self.assertEqual(report["tracked_files"], len(self.tracked))
        with tarfile.open(self.output) as archive:
            self.assertEqual(set(archive.getnames()), self.tracked | {"portable-manifest.json"})
            self.assertTrue(archive.getmember("psr").mode & 0o111)
            self.assertEqual(archive.extractfile("psr").read(), b"committed")
        with self.assertRaises(FileExistsError):
            package(self.root, output=self.output)

    def test_reference_hashes_match_payload_and_dry_run(self):
        self.write(self.config, b'{"files":["../untracked"]}')
        dry = package(self.root, include_reference=True)
        self.assertFalse(self.output.exists())
        report = package(self.root, "demo", self.output, include_reference=True)
        self.assertEqual(report, dry)
        with tarfile.open(self.output) as archive:
            self.assertEqual(json.load(archive.extractfile("portable-manifest.json")), report)
            for name, entry in report["references"].items():
                data = archive.extractfile(name).read()
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(entry["verified"], name.endswith(self.asset))
            self.assertEqual(len(report["references"]), 2)

    def test_missing_or_changed_reference_fails_without_output(self):
        asset = self.root / self.scene / self.asset
        asset.write_bytes(b"mismatch")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            package(self.root, output=self.output, include_reference=True)
        self.assertFalse(self.output.exists())
        asset.unlink()
        with self.assertRaises(FileNotFoundError):
            package(self.root, include_reference=True)

    def test_workspace_symlink_is_rejected(self):
        asset = self.root / self.scene / self.asset
        asset.unlink()
        asset.symlink_to(self.root / "psr")
        with self.assertRaisesRegex(ValueError, "symlink"):
            package(self.root, include_reference=True)

    def test_scene_selection_and_path_traversal(self):
        self.write("user/scenes/other/scene.json", b"{}")
        self.write(self.config, b'{"files":["../../psr"]}')
        self.commit()
        for scene in (None, "../other", "missing", "demo/*"):
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                package(self.root, scene)
        with self.assertRaisesRegex(ValueError, "Invalid reference"):
            package(self.root, "demo", include_reference=True)
        package(self.root, "other", self.output)
        with tarfile.open(self.output) as archive:
            self.assertIn("user/scenes/other/scene.json", archive.getnames())
            self.assertFalse(any(self.scene in name for name in archive.getnames()))


if __name__ == "__main__":
    unittest.main()
