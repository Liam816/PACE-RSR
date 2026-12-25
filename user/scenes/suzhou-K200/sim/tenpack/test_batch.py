"""Checks on candidate variation, sampling geometry and duplicate rejection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rgbd9 import assets
from turn_box.task import Start

from . import collect, original, report


class TestTenpack(unittest.TestCase):
    @unittest.skipUnless(all(assets.available(i) for i in range(1, 10)), "Convert the scans first")
    def test_distinct_seed_streams(self):
        for i in range(1, 10):
            starts = set()
            labels = set()
            for j in range(20):
                k = i + 10 * j
                p, face = collect.proposal(i, k, 0, collect.SEED)
                self.assertEqual(collect.proposal(i, k, 0, collect.SEED), (p, face))
                self.assertNotEqual(collect.proposal(i, k, 0, collect.SEED + 1)[0], p)
                self.assertNotEqual(collect.proposal(i, k, 1, collect.SEED)[0], p)
                starts.add((p.x, p.y, p.phi))
                labels.add(face)
            self.assertEqual(len(starts), 20)
            self.assertGreaterEqual(len(labels), 2)

    def test_failed_audit_withdraws_provisional_success(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = folder / "summary.json"
            summary.write_text(json.dumps(dict(success=True, slot=3)))
            collect.reject(folder, ["head label"])
            self.assertFalse(summary.exists())
            self.assertEqual(json.loads((folder / "rejected.json").read_text()),
                             dict(success=False, slot=3, failures=["head label"]))

    def test_reference_side_is_flip_invariant(self):
        for tilt in (-30.0, -3.0, 0.0, 3.0, 30.0):
            values = []
            for flip in (0, 1):
                pose = Start(1.31, -0.38, tilt - 90.0, flip, 170.0).pose
                values.append(original.infeed(np.asarray(pose), flip))
            np.testing.assert_allclose(
                values[0]["front_endpoints_mm"], values[1]["front_endpoints_mm"]
            )
            self.assertAlmostEqual(values[0]["tilt_deg"], tilt)

    def test_both_ends_matter(self):
        self.assertTrue(original.valid({"tilt_deg": 30.0, "front_endpoints_mm": [-300.0, 300.0]}))
        self.assertFalse(original.valid({"tilt_deg": 0.0, "front_endpoints_mm": [-301.0, -60.0]}))
        self.assertFalse(original.valid({"tilt_deg": -30.1, "front_endpoints_mm": [10.0, 110.0]}))

    def test_duplicate_physics_rejected_even_with_different_commands(self):
        row = {
            "start_xy_yaw": [1.3, -0.3, -90],
            "orientation": "straight",
            "front_endpoints_mm": [0.0, 0.0],
            "tilt_deg": 0.0,
            "pads_mm": np.zeros((2, 101, 3)),
            "label_face": "+Y",
            "duration_s": 80.0,
            "action_sha256": "a",
            "pose_sha256": "b",
            "min_margin_mm": 10.0,
            "min_seals": 13,
            "yaw_error_deg": 0.1,
            "final_center_error_mm": -38.5,
        }
        second = dict(row, action_sha256="c", start_xy_yaw=[1.29, -0.29, -90.0])
        result = report.distribution([row, second], False)
        self.assertEqual(result["max_final_center_error_mm"], 38.5)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["distinct_pad_paths"])
        self.assertFalse(result["checks"]["distinct_joint_paths"])

    def test_setup(self):
        configs = [original.draw_setup(k) for k in range(1, 21)]
        self.assertEqual(len({cfg.label for cfg in configs}), 4)
        self.assertEqual(len({k for k, _ in report.CARTONS}), 10)
        self.assertEqual(len(report.SLOTS), 200)

    def test_same_xy_cell_rejects_different_angles(self):
        from .spacing import xy

        a = {"scan": {"index": 3}, "initial_pose": [1.28291, -0.57876, 0.934, 1, 0, 0, 0]}
        b = {"start": {"x": 1.28276, "y": -0.57875, "phi": -87.09}}
        self.assertEqual(xy(a), xy(b))
        b["start"]["y"] -= 0.001
        self.assertNotEqual(xy(a), xy(b))
