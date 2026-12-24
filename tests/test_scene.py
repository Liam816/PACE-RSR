"""Scene registration, argument forwarding and environment isolation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foundation.scene import Scene
from foundation.validation import Episode, RuleSet, Violation, require

ROOT = Path(__file__).resolve().parents[1]


class SceneTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="PSR 场景 ")
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        shutil.copy2(ROOT / "psr", self.repo)
        shutil.copytree(ROOT / "templates", self.repo / "templates")
        self.root = self.repo / "user/scenes/new-arm"
        self.env = dict(os.environ, PYTHONPATH=str(ROOT))
        self.env.pop("PSR_PROFILE", None)
        self.cli("new", "new-arm")

    def cli(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, self.repo / "psr", *args], cwd=self.repo.parent,
            capture_output=True, text=True, env=self.env,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result

    def test_discover_and_create_once(self):
        self.assertIn("new-arm", self.cli("list").stdout)
        self.assertIn("quality", self.cli("show", "new-arm").stdout)
        self.assertTrue((self.root / "sim/model.xml").is_file())
        self.cli("new", "new-arm", code=2)
        self.cli("new", "../outside", code=2)
        self.cli("run", "new-arm", "missing", code=2)
        self.cli("run", "new-arm", "--profile", "missing", code=2)

    def test_profile_precedence(self):
        scene = Scene.load(self.root)
        with patch.dict(os.environ, PSR_PROFILE="quality"):
            self.assertEqual(scene.rendering()["rays"], 4)
            self.assertEqual(scene.profile("fast"), "fast")

    def test_run_script_gets_local_cwd_and_literal_arguments(self):
        script = self.root / "run.sh"
        script.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$PSR_PROFILE" "$@" > called\nexit 7\n')
        self.env["PSR_PROFILE"] = "fast"
        extra = ["--model", "模型 01", "$(exit 9)", "*"]
        self.cli("run", "new-arm", "--profile", "quality", "--", *extra, code=7)
        actual = (self.root / "called").read_text().splitlines()
        self.assertEqual(actual, [str(self.root.resolve()), "quality", *extra])

    def test_invalid_parameters_fail_before_launch(self):
        manifest = self.root / "scene.json"
        config = json.loads(manifest.read_text())
        for options in ({"samples": 0}, {"rays": True}, {"static_cache": 1}, {"ray": 2}):
            with self.subTest(options=options):
                config["rendering"]["profiles"]["fast"] = options
                manifest.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    Scene.load(self.root)

    def test_script_outside_scene_is_rejected(self):
        path = self.root / "scene.json"
        path.write_text(json.dumps({"default_task": "go", "tasks": {"go": ["../../../psr"]}}))
        with self.assertRaises(ValueError):
            Scene.load(self.root)


class ValidationTests(unittest.TestCase):
    def test_report_and_violation_identify_the_rule(self):
        def supported(episode):
            require(episode.data["height"] > 0, "below floor")
            return {"ok": True}

        rules = RuleSet("lift", (supported,))
        self.assertEqual(rules.validate(Episode(None, {"height": 1}, {})), {"supported": {"ok": True}})
        with self.assertRaisesRegex(Violation, "lift/supported: below floor"):
            rules.validate(Episode(None, {"height": -1}, {}))
