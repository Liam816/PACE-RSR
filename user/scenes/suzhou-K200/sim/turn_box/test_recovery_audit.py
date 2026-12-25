"""Recovery requires physical separation or angular slip, not just a success label."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from constraints.core import Episode, Violation
from rgbd9.dataset import verified_recovery
from .recovery_audit import release, transport


def episode(mode="regrip"):
    # Restrict these synthetic 1 kHz fixtures to the pickup and peel windows.
    n = 2050
    ev = dict(on_i=100, pull_i=300, off_i=1600, peel_end_i=1900)
    q = np.zeros((n, 7))
    t = np.arange(n)
    q[:, 1] = np.interp(t, [300, 500, 1160, 1360, 1600], [0.0, 0.12, 0.12, 0.15, 0.48])
    yaw = np.interp(t, [300, 500, 1360, 1600], [-70.0, -50.0, -50.0, 0.0])
    valves = np.zeros((n, 2), bool)
    valves[100:1600, 1] = True
    seal = np.zeros((n, 2, 14), bool)
    seal[120:1670, 1] = True
    seal[1630:, 1, :5] = False
    touch = np.zeros((n, 2), bool)
    touch[110:1750, 1] = True
    if mode is not None:
        fault = ev["suction_recovery"] = dict(
            mode=mode, detected_i=550, target_yaw_deg=6.0, probes=[], observations=[]
        )
        if mode == "partial":
            seal[500:, 1, 6:] = False
            seal[1420:, 1] = False
            touch[1450:, 1] = False
            q[:, 1] = np.interp(t, [300, 500, 1380], [0.0, 0.12, 0.38])
            yaw = np.interp(t, [300, 500, 1380], [-56.0, -28.0, -2.0])
        else:
            seal[500:700, 1] = False
            touch[540:660, 1] = False
            if mode == "retry":
                seal[850:1100, 1] = False
                touch[970:1080, 1] = False
                fault["probes"].append(dict(start_i=750, end_i=950, followed=False))
            fault["probes"].append(dict(start_i=1160, end_i=1360, followed=True))
        fault["observations"] = [
            dict(
                tick=550,
                pose=[0.0, 0.12, yaw[550]],
                pad=[0.0, 0.0, 0.0],
                yaw_deg=-50.0,
                contact=bool(touch[549, 1]),
            )
        ]
    q[:, 3], q[:, 6] = np.cos(np.radians(yaw) / 2), np.sin(np.radians(yaw) / 2)
    plate = yaw.copy()
    if mode == "partial":
        plate[1200:1600] += 8.0
    normal = np.c_[np.cos(np.radians(plate)), np.sin(np.radians(plate)), np.zeros(n)]
    peel = np.radians(np.interp(t[1600:], [1600, 1900], [0.0, 25.0]))
    normal[1600:] = np.c_[np.cos(peel), np.zeros(len(peel)), np.sin(peel)]
    pads = np.zeros((n, 2, 3))
    pads[1160:1361, 1, 1] = np.linspace(0, 0.038, 201)
    pads[1600:, 1, 0] = -np.linspace(0, 0.05, n - 1600)
    data = dict(
        qpos=q,
        valves=valves,
        sealed=seal,
        touch=touch,
        vac_force=seal.astype(float),
        right_normal=normal,
        pads=pads,
        compression=np.zeros_like(seal, float),
    )
    return Episode(SimpleNamespace(opt=SimpleNamespace(timestep=0.001)), data, ev)


class RecoveryAudit(unittest.TestCase):
    def test_ordinary_grip_is_still_continuous(self):
        ep = episode(None)
        self.assertTrue(transport(ep.data, ep.events)["held"])
        release(ep)
        ep.data["sealed"][800, 1, :3] = False
        self.assertFalse(transport(ep.data, ep.events)["held"])

    def test_same_pulse_regrip_and_retry(self):
        for mode, starts in [("regrip", [700]), ("retry", [700, 1100])]:
            with self.subTest(mode=mode):
                ep = episode(mode)
                ev = transport(ep.data, ep.events)
                self.assertTrue(all(ev[k] for k in ("held", "released", "pull", "turn")))
                self.assertEqual(ev["min_seals"], 0)
                self.assertEqual([p["reseal_i"] for p in ev["probes"]], starts)
                self.assertGreater(release(ep)["peel_deg"], 20)
                ep.data["right_normal"][1600:] = [1.0, 0.0, 0.0]
                with self.assertRaises(Violation):
                    release(ep)

    def test_weak_grip_is_not_a_regrip(self):
        for key, indices, value in (
            ("valves", (600, 1), False),
            ("valves", (600, 0), True),
            ("sealed", (slice(500, 700), 1), True),
            ("touch", (slice(560, 660), 1), True),
            ("sealed", (slice(1100, 1600), 1, slice(0, 3)), False),
            ("vac_force", (slice(0, 500), 1), 0.0),
            ("qpos", (slice(1160, 1361), 1), 0.12),
        ):
            with self.subTest(key=key, indices=indices):
                ep = episode()
                ep.data[key][indices] = value
                self.assertFalse(transport(ep.data, ep.events)["held"])

    def test_retry_needs_two_attempts_and_an_observed_loss(self):
        ep = episode("retry")
        event = ep.events["suction_recovery"]
        event["probes"][0]["followed"] = True
        self.assertFalse(transport(ep.data, ep.events)["held"])
        event["probes"].pop(0)
        self.assertFalse(transport(ep.data, ep.events)["held"])
        event["detected_i"] += 1
        with self.assertRaises(Violation):
            transport(ep.data, ep.events)

    def test_partial_requires_shortfall_slip_and_clear_withdrawal(self):
        ep = episode("partial")
        evidence = transport(ep.data, ep.events)
        self.assertTrue(all(evidence[k] for k in ("held", "released", "pull", "turn")))
        self.assertAlmostEqual(evidence["max_slip_deg"], 8.0)
        self.assertTrue(release(ep)["detached_before_vent"])
        ep.data["sealed"][510:1420, 1] = False
        self.assertFalse(transport(ep.data, ep.events)["held"])
        ep = episode("partial")
        ep.data["pads"][1600:] = 0.0
        with self.assertRaises(Violation):
            release(ep)
        ep.events["suction_recovery"]["target_yaw_deg"] = 0.0
        self.assertFalse(transport(ep.data, ep.events)["held"])
        ep.events["suction_recovery"]["target_yaw_deg"] = 6.0
        ep.data["right_normal"][1200:1600] = [np.cos(0.07), -np.sin(0.07), 0.0]
        self.assertFalse(transport(ep.data, ep.events)["held"])

    def test_publication_recomputes_evidence_and_rejects_stale_replay(self):
        ep = episode()
        evidence = transport(ep.data, ep.events)
        row = dict(
            events=ep.events,
            suction_recovery=evidence,
            min_transport_seals=0,
            success=True,
            task="dual_arm_turn_and_center",
            checks=dict(held=True),
            peak_powered_utilization=0.98,
            seal_breaks=[{"step": 500}],
        )
        replay = dict(success=True, max_abs_qpos_error=0.0, suction_recovery=evidence)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "trajectory.npz", **ep.data)
            log = root / "replay.json"
            log.write_text(json.dumps(replay))
            self.assertEqual(verified_recovery(root, row), evidence)
            log.write_text(json.dumps(dict(replay, suction_recovery=None)))
            with self.assertRaises(ValueError):
                verified_recovery(root, row)
            log.write_text(json.dumps(replay))
            ep.data["valves"][500:700] = False
            np.savez(root / "trajectory.npz", **ep.data)
            with self.assertRaises(ValueError):
                verified_recovery(root, row)
            del ep.events["suction_recovery"]
            with self.assertRaises(ValueError):
                verified_recovery(root, row)
