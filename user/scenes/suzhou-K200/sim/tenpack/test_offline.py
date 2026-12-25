"""Offline rendering, archive integrity and restart checks with tiny sensor stubs."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import cameras, pipeline, report


class OfflineRecording(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sim = Path(tmp.name).resolve()
        self.src = self.sim / "verified"
        self.root = self.sim / "results" / "new"
        self.root.parent.mkdir()
        self.profile = self.sim / "fit.json"
        self.profile.write_text("{}")
        self.profile.with_name("alignment.jpg").touch()
        self.cli = ["tenpack", "--render-from", str(self.src), "--folder", str(self.root), "--only", "1"]
        self.make_episode(1)

    def make_episode(self, slot):
        src = self.src / f"{slot:02d}"
        src.mkdir(parents=True)
        (src / "scene.xml").write_text("xml")
        (src / "trajectory.npz").write_text("trajectory")
        hashes = {f: cameras.sha(src / f) for f in ("scene.xml", "trajectory.npz")}
        row = {"success": True}
        if slot % 10:
            row.update(sha256=hashes, slot=slot)
            (src / "label.json").touch()
            (src / "sequence.json").touch()
        else:
            (src / "placement.json").touch()
        (src / "replay.json").touch()
        (src / "video.json").write_text(json.dumps({"sha256": hashes}))
        (src / "summary.json").write_text(json.dumps(row))
        (src / "head.mp4").write_text("old")
        return src

    def invoke(self, *args):
        def inline(fn, items, **options):
            return [fn(item) for item in items]

        with (
            patch.object(sys, "argv", [*self.cli, *args]),
            patch.object(pipeline.assets, "SIM", self.sim),
            patch.object(pipeline, "PROFILE", self.profile),
            patch.object(pipeline.sensors, "signature", return_value={"version": 2}),
            patch.object(pipeline.pipeline, "prepare"),
            patch.object(pipeline, "run_tasks", side_effect=inline),
            patch.object(cameras, "record") as record,
            patch.object(report, "verify", return_value={"success": True}) as verify,
            patch.object(report, "metrics", return_value={"slot": 1}),
            patch.object(pipeline.dataset, "export") as export,
            patch.object(pipeline, "sample_slot", side_effect=AssertionError),
        ):
            pipeline.main()
            verify.assert_called_once_with(self.root / "01")
            record.assert_called_once_with(self.root / "01")
            export.assert_not_called()

    def test_copy_only_verified_physics(self):
        with patch.dict(os.environ, {"PSR_BACKEND": "embree"}):
            self.invoke()
            self.invoke("--resume")
            out = self.root / "01"
            self.assertFalse((out / "head.mp4").exists())
            self.assertFalse((out / "video.json").exists())
            data = out / "trajectory.npz"
            source = self.src / "01" / data.name
            self.assertEqual(data.read_bytes(), source.read_bytes())
            self.assertFalse(data.samefile(source))
            os.environ["PSR_BACKEND"] = "optix"
            with self.assertRaisesRegex(ValueError, "camera plan"):
                self.invoke("--resume")
            os.environ["PSR_BACKEND"] = "embree"
            data.write_text("different")
            with self.assertRaisesRegex(ValueError, "different source"):
                self.invoke("--resume")
            self.assertEqual(source.read_text(), "trajectory")

    def test_require_replay_and_matching_capture(self):
        src = self.src / "01"
        self.root.mkdir()
        (src / "replay.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing replay"):
            cameras.stage_episode((self.src, self.root, 1))
        (src / "replay.json").touch()
        (src / "trajectory.npz").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            cameras.stage_episode((self.src, self.root, 1))

    def test_original_carton_historical_hashes(self):
        self.make_episode(10)
        self.root.mkdir()
        with patch.object(report, "verify") as verify, patch.object(report, "metrics"):
            cameras.stage_episode((self.src, self.root, 10))
        verify.assert_called_once_with(self.root / "10")
        self.assertTrue((self.root / "10" / "placement.json").is_file())
        self.assertFalse((self.root / "10" / "video.json").exists())

    def test_reject_unsafe_paths_and_partial_exports(self):
        for opts in (
            ("--kvdb",),
            ("--folder", str(self.src)),
            ("--only", "1", "1"),
            ("--only", "201"),
            ("--suction-recovery-ratio", "0.1"),
            ("--verify",),
        ):
            with self.subTest(opts), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.invoke(*opts)
        self.assertFalse(self.root.exists())

    def test_camera_cache_matches_both_sources_and_backend(self):
        folder = self.src / "01"
        (folder / "label.json").write_text("{}")
        (folder / "label-video.json").write_text("{}")
        (folder / "observations.npz").write_text("obs")
        (folder / "fisheye_1.mp4").write_text("fish")
        for movie, sidecar in (("head.mp4", "video.json"), ("fisheye_1.mp4", "fisheye_1.json")):
            files = ("scene.xml", "trajectory.npz", "observations.npz", movie)
            hashes = {name: cameras.sha(folder / name) for name in files}
            (folder / sidecar).write_text(json.dumps({"sha256": hashes, "alignment": {}}))
        with (
            patch.dict(os.environ, {"PSR_BACKEND": "embree"}),
            patch.object(pipeline.sensors, "signature", return_value={}),
            patch.object(cameras.labels, "verified", return_value=True),
            patch.object(cameras.render, "render", side_effect=AssertionError),
            patch.object(cameras.kvdb_fisheye, "render_fisheye", side_effect=AssertionError),
        ):
            cameras.record(folder)
            os.environ["PSR_BACKEND"] = "optix"
            with self.assertRaisesRegex(ValueError, "Different camera backend"):
                cameras.record(folder)
            os.environ["PSR_BACKEND"] = "embree"
            (folder / "fisheye_1.mp4").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed fisheye"):
                cameras.record(folder)
            (folder / "observations.npz").write_text("bad")
            with self.assertRaisesRegex(ValueError, "Changed observations"):
                cameras.record(folder)

    def test_interrupted_recording_retained_when_resuming(self):
        self.root.mkdir()
        movie = self.root / "head.mp4"
        names = ("head.mp4", "video.json")
        with self.assertRaises(OSError), cameras._outputs(self.root, names):
            movie.write_text("partial")
            raise OSError("interrupted")
        with cameras._outputs(self.root, names):
            self.assertFalse(movie.exists())
            movie.write_text("complete")
        self.assertEqual(next(self.root.glob("interrupted-*/head.mp4")).read_text(), "partial")
        with self.assertRaisesRegex(ValueError, "Unverified video"), cameras._outputs(self.root, names):
            self.fail("An unverified cache must never be overwritten")
