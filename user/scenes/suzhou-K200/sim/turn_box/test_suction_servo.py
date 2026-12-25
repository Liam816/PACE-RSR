"""Fault contacts, visual responses and reproducible recovery settings."""

from dataclasses import asdict
import unittest
import xml.etree.ElementTree as ET
import numpy as np

from rgbd9 import assets, full
from tenpack import collect
from . import heavy, leak
from .feedback import Servo
from .suction_servo import Pull, lost


class PoweredRecovery(unittest.TestCase):
    def test_relative_errors(self):
        # Same plate pose in the carton frame at two world orientations.
        half = np.array([0.20, 0.16, 0.15])
        for a, pad in [(0, [0.81, 0.5, 0.84]), (90, [1.0, 0.31, 0.84])]:
            obs = dict(pose=[1.0, 0.5, a], pad=pad, yaw_deg=a)
            self.assertFalse(lost(obs, half, 0))
            self.assertTrue(lost(dict(obs, yaw_deg=a + 12), half, 0))
            self.assertTrue(lost(obs, half, 0.035))

    def test_scene_profile(self):
        for mode in leak.MODES:
            plan = full.Pick(1.3, -0.35, -80.0)
            scene = ET.fromstring("<mujoco><custom/></mujoco>")
            leak.apply(scene, mode, 71, plan)
            profile = leak.sample(mode, 71, plan)
            meta = dict(mode=mode, profile=profile.snapshot(), target_yaw_deg=plan.end_phi)
            row = dict(events=dict(suction_recovery=meta), dynamics=dict(seed=71), plan=asdict(plan))
            leak.verify(scene, row)
            self.assertNotEqual(profile, leak.sample(mode, 72, plan))
            with self.assertRaises(ValueError):
                leak.verify(scene, {})
            scene.find("custom/numeric").set("data", "0")
            with self.assertRaises(ValueError):
                leak.verify(scene, row)

    @unittest.skipUnless(assets.available(7), "Convert the scans first")
    def test_same_valve_probe_and_reseat(self):
        i, slot, attempt = 7, 127, 1
        s, _ = collect.recovery_pick(i, slot, attempt, collect.SEED, "retry")
        key = collect.physics_key(i, collect.SEED, slot, attempt, "retry")
        m = full.model(i, s, physics_seed=key, recovery_mode="retry")
        cmd, ev = full.pickup(m, s)
        e = heavy.Engine(m, cmd, half=assets.half(i))
        self.assertEqual(e.profile, leak.sample("retry", key, s))
        info = ev["suction_recovery"] = dict(probes=[], observations=[])
        servo = Servo(e, ev, collect.make_guard(m))
        Pull(servo, s).control()
        self.assertEqual([p["followed"] for p in info["probes"]], [False, True])
        self.assertGreaterEqual(e.sealed[1].sum(), heavy.MIN_SEALS)
        self.assertTrue(e.valves[1])
        self.assertGreaterEqual(len(e.breaks), 2 * heavy.MIN_SEALS)
        e.reset()
        self.assertIsNone(e.leak.origin)
        self.assertFalse(e._failed.any())
        self.assertTrue((e.leak.scale == 1.0).all())
