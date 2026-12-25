"""Quota planning, restart semantics and success-vs-attempt accounting."""

from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import quota


class SuctionQuota(unittest.TestCase):
    def test_default_slot_assignment(self):
        with patch.dict(os.environ, {}, clear=True):
            plan = quota.settings(42)
            self.assertEqual(plan["ratio"], 0.10)
            self.assertEqual(plan["counts"], {"partial": 8, "regrip": 8, "retry": 4})
            slots = plan["slots"]
            self.assertEqual(Counter(slots.values()), plan["counts"])
            self.assertNotEqual(slots, quota.settings(43)["slots"])
            for k in range(1, quota.TOTAL + 1):
                selected = quota.mode(k, 42)
                self.assertEqual(selected, slots.get(str(k)))
                if selected:
                    self.assertIn(k % 10, quota.ELIGIBLE[selected])
                    self.assertNotEqual(k % 10, 0)
                    self.assertNotIn(k, quota.protected(42, k % 10))

    def test_preserve_coverage_at_capacity(self):
        for seed in (25122026, 42):
            plan = quota.settings(seed, 0.51)
            slots = {int(k) for k in plan["slots"]}
            self.assertEqual(len(slots), 102)
            for i in quota.ELIGIBLE["partial"]:
                self.assertTrue(slots.isdisjoint(quota.protected(seed, i)))
            self.assertTrue(slots.isdisjoint({184, 185, 187}))
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                quota.settings(seed, 0.515)

    def test_supported_ratios(self):
        with patch.dict(os.environ, {"K200_SUCTION_RECOVERY_RATIO": "0"}):
            self.assertFalse(quota.settings(3)["slots"])
            self.assertEqual(len(quota.settings(3, 0.015)["slots"]), 3)
        for ratio in (-1, True, 0.0001, 0.999, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                quota.settings(42, ratio)

    def test_overlapping_model_constraints(self):
        # One model is fully reserved for regrip and retry. A greedy random
        # partial assignment to that carton would make an exact plan impossible.
        groups = dict(partial=[1, 2], regrip=[1], retry=[1])
        plan = quota.settings(17, 0.14, eligible=groups)
        self.assertEqual(Counter(int(k) % 10 for k in plan["slots"]), {1: 17, 2: 11})
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            quota.settings(17, 0.15, eligible=groups)
        with self.assertRaisesRegex(ValueError, "indices"):
            quota.settings(17, 0.1, eligible=dict(groups, partial=[10]))

    def test_frozen_plan_and_tampering(self):
        batch = dict(seed=17, suction_recovery=quota.settings(17, 0.10))
        with patch.dict(os.environ, {"K200_SUCTION_RECOVERY_RATIO": "0"}):
            self.assertEqual(quota.saved_plan(batch)["ratio"], 0.10)
        batch["suction_recovery"]["slots"].popitem()
        with self.assertRaisesRegex(ValueError, "Invalid"):
            quota.saved_plan(batch)

    def test_resume_cannot_mix_ratios(self):
        from . import pipeline

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}),
            patch.object(pipeline.assets, "SIM", Path(tmp).resolve()),
            patch.object(pipeline.pipeline, "prepare") as prepare,
            patch.object(pipeline, "PROFILE", Path(tmp) / "head-fit.json"),
            patch.object(pipeline, "ProcessPoolExecutor", side_effect=StopIteration),
        ):
            pipeline.PROFILE.write_text("{}")
            pipeline.PROFILE.with_name("alignment.jpg").touch()
            root = Path(tmp) / "results" / "demo"
            cli = ["tenpack", "--folder", str(root), "--no-kvdb", "--suction-recovery-ratio"]
            with patch.object(sys, "argv", [*cli, "0"]), self.assertRaises(StopIteration):
                pipeline.main()
            recorded = json.loads((root / "settings.json").read_text())
            self.assertEqual(recorded["suction_recovery"]["slots"], {})
            self.assertIsNone(quota.mode(1, recorded["seed"]))
            with (
                patch.object(sys, "argv", [*cli, "0.1", "--resume"]),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                pipeline.main()
            prepare.assert_called_once()

    def test_publication_requires_exact_slot_and_observation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "attempts"
            directory.mkdir()
            rows = []
            batch = dict(seed=17, suction_recovery=quota.settings(17, 0.10))
            for slot in range(1, 201):
                mode = quota.mode(slot, 17, 0.10)
                events = dict(suction_recovery=dict(mode=mode)) if mode else {}
                rows.append(dict(slot=slot, events=events, success=True, attempt=1))
                if slot % 10:
                    trial = dict(slot=slot, seed=17, recovery_mode=mode)
                    failed = dict(trial, observed_loss=False, failures=["IK"], attempt=0)
                    passed = dict(trial, observed_loss=bool(mode), failures=[], attempt=1)
                    path = directory / f"{slot:02d}.jsonl"
                    path.write_text(json.dumps(failed) + "\n" + json.dumps(passed) + "\n")
            result = quota.audit(root, rows, batch)
            self.assertEqual(sum(result["scan_attempts"].values()), 360)
            self.assertEqual(sum(result["scan_observed_losses"].values()), 20)
            self.assertEqual(result["accepted"], result["target"])
            slot = int(next(iter(result["slots"])))
            path = directory / f"{slot:02d}.jsonl"
            path.write_text(path.read_text().replace("true", "false"))
            with self.assertRaisesRegex(ValueError, "evidence"):
                quota.audit(root, rows, batch)
            rows[slot - 1]["events"] = {}
            with self.assertRaisesRegex(ValueError, "quota"):
                quota.audit(root, rows, batch)
