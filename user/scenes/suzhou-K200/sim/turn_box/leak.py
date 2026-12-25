"""Seeded seal fatigue for loaded side pulls, in SI units except for degrees.

Engineering priors, not rated vacuum or measured material parameters.  Store
the actual draw with the scene so replay needs neither a sampler nor a policy.
"""

from dataclasses import dataclass, asdict
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from build import DT

VERSION = "cup_leak_v1"
MODES = ("partial", "regrip", "retry")


@dataclass(frozen=True)
class Profile:
    mode: str
    seed: int
    turn_deg: float
    decay_s: float
    patch_depth_m: float
    probe_travel_m: float
    stagger_s: tuple

    def snapshot(self):
        return dict(asdict(self), model=VERSION, stagger_s=list(self.stagger_s), measured=False)

    def values(self):
        return [
            MODES.index(self.mode),
            self.seed,
            self.turn_deg,
            self.decay_s,
            self.patch_depth_m,
            self.probe_travel_m,
            *self.stagger_s,
        ]


def sample(mode, seed, plan):
    """Stratify low and high endurance seals by the planned sweep of the grasp."""
    if mode not in MODES or seed is None:
        raise ValueError("Use a supported suction recovery mode and a packing seed")
    rng = np.random.default_rng([seed, 9421])
    late = mode == "partial"
    sweep = plan.end_phi - plan.phi
    # The outer columns peel first. A narrow central strip can still pull
    # after loss of the moment arm. Shorter-lived seals leak across the array.
    columns = np.abs(np.r_[np.arange(-2, 3), np.arange(-1.5, 2), np.arange(-2, 3)])
    lag = (2 - columns) * (0.31 if late else 0.027) + rng.uniform(0, 0.026, 14)
    return Profile(
        mode,
        seed,
        rng.uniform(0.632, 0.702) * sweep if late else rng.uniform(0.29, 0.42) * sweep,
        rng.uniform(0.165, 0.216) if late else rng.uniform(0.095, 0.136),
        0.019 if mode == "retry" else 0.006,
        rng.uniform(0.002, 0.005),
        tuple(lag.tolist()),
    )


def apply(root, mode, seed, plan):
    if mode is None:
        return
    profile = sample(mode, seed, plan)
    ET.SubElement(
        root.find("custom"), "numeric", name=VERSION, data=" ".join(map(str, profile.values()))
    )


def read(m):
    idx = mj.mj_name2id(m, mj.mjtObj.mjOBJ_NUMERIC, VERSION)
    if idx < 0:
        return None
    a = m.numeric(idx).data.tolist()
    if len(a) != 20 or a[0] not in range(3) or not np.isfinite(a).all() or min(a[2:]) <= 0:
        raise ValueError("Invalid suction profile")
    return Profile(MODES[int(a[0])], int(a[1]), *a[2:6], tuple(a[6:]))


class Leak:
    """One physical loss per contact, with reseating allowed after separation."""

    def __init__(self, profile):
        self.profile = profile
        self.stagger = np.asarray(profile.stagger_s)
        self.scale = np.ones(28)
        self.acquired = self.origin = self.start = None
        self.clear = 0

    def update(self, e):
        # Called once per integration tick, never on MuJoCo overload rollback.
        if not e.valves[1]:
            return
        pad = e.d.site("pad_R").xpos
        if self.start is not None and not e.sealed[1].any():
            # No latching until there has been real clearance for 80 ms.
            touching = any(
                e.cart in pair and any(e.cups.get(g, -1) >= 14 for g in pair)
                for pair in e.d.contact.geom
            )
            self.clear = 0 if touching else self.clear + 1
            if self.clear >= round(0.08 / DT):
                self.acquired = self.start = None
                self.scale.fill(1.0)
                e._failed[1] = False
                self.clear = 0
            return
        if not e.sealed[1].any():
            return
        if self.acquired is None:
            self.acquired = pad.copy()
        if self.start is None:
            if self.origin is None:
                yaw = np.degrees(np.arctan2(*e.d.xmat[e.box, [3, 0]]))
                if yaw - self.initial_yaw < self.profile.turn_deg:
                    return
                self.origin = self.acquired.copy()
            else:
                # A small change of height can land on the same porous band.
                if abs(self.acquired[2] - self.origin[2]) > self.profile.patch_depth_m:
                    return
                # Only tension on a new outward draw opens a leak.
                normal = e.d.xmat[e.box].reshape(3, 3)[:, 0]
                if (self.acquired - pad) @ normal < 0:
                    self.acquired = pad.copy()
                if (self.acquired - pad) @ normal < self.profile.probe_travel_m:
                    return
            self.start = e.i
        elapsed = (e.i - self.start) * DT
        u = np.clip((elapsed - self.stagger) / self.profile.decay_s, 0.0, 1.0)
        self.scale[14:] = 1.0 - 0.9999 * u * u * (3.0 - 2.0 * u)


def verify(root, row):
    """Validate the original scene settings even when using a cached replay."""
    event = row.get("events", {}).get("suction_recovery")
    node = root.find(f".//numeric[@name='{VERSION}']")
    if event is None and node is None:
        return
    if not event or node is None or "dynamics" not in row:
        raise ValueError("Missing recovery profile or log")
    from types import SimpleNamespace

    plan = SimpleNamespace(**row["plan"])
    profile = sample(event["mode"], row["dynamics"]["seed"], plan)
    if (
        event.get("profile") != profile.snapshot()
        or event.get("target_yaw_deg") != plan.end_phi
        or not np.array_equal(np.fromstring(node.get("data"), sep=" "), profile.values())
    ):
        raise ValueError("Changed recovery settings")
