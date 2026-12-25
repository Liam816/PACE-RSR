"""Short-side entry at the outer limit of right-arm reach.

A straight or clockwise box must start closer to the robot. Its projected
corner would cross the deck edge if its centre were held at that X through
the turn. With all three rows of cups sealed, the gripper sweeps a shallow
arc toward the middle of the deck and then back toward the handover.
"""

from dataclasses import asdict, replace

import numpy as np
from scipy.interpolate import CubicSpline

from build import AJ, DT, HALF, SEAM
from constraints.core import Episode, require
from constraints.turn_box import (
    MAX_OVERHANG_M,
    TABLE_RESERVE_M,
    DeckGuard,
    deck_bounds,
    deck_margins,
    footprint,
    transport,
)
from motion import smooth
from turn_box import arms, heavy, dynamics, parcel, table_grip, varied, vision
from turn_box import collect_varied as cv
from turn_box.batch import archive, save
from turn_box.record import record

# Centre X, front panel centre distance from seam, long-axis tilt, pad offset.
WINDOWS = (
    (1.303, -0.095, 1.8, -0.036),
    (1.280, 0.010, -5.5, -0.054),
    (1.309, 0.040, -0.7, -0.055),
    (1.272, -0.046, -7.5, -0.057),
    (1.297, 0.175, 2.1, -0.042),
    (1.283, 0.103, -4.8, -0.055),
    (1.294, -0.142, 0.0, -0.049),
    (1.270, 0.062, -7.0, -0.055),
    (1.295, 0.115, -1.1, -0.044),
    (1.278, -0.072, -6.2, -0.058),
    (1.310, -0.044, 0.6, -0.051),
    (1.280, -0.009, -5.1, -0.050),
    (1.284, -0.210, 1.6, -0.052),
)


def draw(seed, setup):
    slot = setup.variant - 5
    x, y, tilt, offset = WINDOWS[slot]
    start, motion = varied.sample(seed, None, "near")
    u = np.random.default_rng([seed, 1007, slot]).uniform
    phi = tilt + u(-0.68, 0.68) - 90.0
    start = replace(
        start,
        x=x + u(-0.003, 0.003),
        phi=phi,
        flip=setup.flip,
        y=SEAM + HALF[0] * np.sin(np.deg2rad(phi)) + y + u(-0.014, 0.014),
    )
    motion = replace(
        motion,
        offset=offset + u(-0.0015, 0.0015),
        approach_error=u(1.0, 3.0),
        seal_error=u(-0.13, 0.12),
        draw=u(0.010, 0.013),
        duration=u(4.81, 5.29),
        wrist=u(12.0, 22.0),
        lead=u(0.50, 0.90),
        preload=u(0.0137, 0.0148),
    )
    return start, motion


def plan_motion(start, motion):
    s = table_grip.plan_motion(motion)
    lever = float(np.clip((-s.offset - 0.020) / 0.035, 0.0, 1.0))
    return replace(s, handoff_y=0.577 - 0.003 * lever, handoff_phi=-0.59 - 0.48 * lever)


def pickup(model, start, motion):
    s = plan_motion(start, motion)
    f = np.linspace(0.0, 1.0, 221)
    u = arms.joint_roll(f, 1.0, 0.32)
    x0 = start.x - s.draw
    mid = 1.365
    target = x0 + (mid - x0) * smooth(u / 0.38) + (s.handoff_x - mid) * smooth((u - 0.40) / 0.60)
    nominal = x0 + (s.handoff_x - x0) * (u + 0.12 * u * (1 - u))
    mm = 1000 * (target - nominal) + table_grip._compliance(s.lead)(f)
    spline = CubicSpline(f, mm, bc_type="clamped")
    return table_grip._stroke(model, start, s, correction=spline)


class Sweep(varied.Policy):
    """Keep the measured-pose handovers, detector and home return from Policy."""

    def __init__(self, m, start, motion, setup):
        self.m, self.s, self.setup = m, motion, setup
        self.guard = DeckGuard(m)
        self.approach = None
        self.detect = vision.Detector(m, [parcel.label(setup.label)])
        self.transitions = []
        self.cmd, self.events = pickup(m, start, motion)
        self.plan = plan_motion(start, motion)
        self.engine = heavy.Engine(m, self.cmd)
        self.failure = None


class SealedSweep(cv.SingleLabel):
    """Measure the powered arc separately from drift during passive motion."""

    def travel(self, a, e):
        residual, table = cv.correction(a, e)
        strokes = [1000 * table[i:j].sum() for _, i, j in cv.corrections(e)]
        require(all(v <= 60.0 for v in strokes), "excessive table correction")
        require(table.max() <= 0.10 * DT, "table correction too fast")
        active = a["valves"][:-1, 1] & (a["sealed"][:-1, 1].sum(1) >= heavy.MIN_SEALS)
        sweep = np.where(active, np.maximum(np.diff(residual), 0.0), 0.0)
        require(sweep.sum() < 0.13 and sweep.max() <= 0.18 * DT, "excessive powered sweep")
        unpowered = residual - np.r_[0.0, np.cumsum(sweep)]
        return {
            "max_uncontrolled_mm": transport(unpowered, self.rebound_tolerance_m),
            "powered_arc_mm": 1000 * sweep.sum(),
            "powered_peak_mm_s": 1000 * sweep.max() / DT,
            "correction_mm": 1000 * table.sum(),
            "correction_strokes_mm": strokes,
            "correction_max_speed_mm_s": 1000 * table.max() / DT,
        }

    def carton(self, episode):
        a, e, m = episode.data, episode.events, episode.model
        q = a["qpos"]
        x = q[:, -7]
        travel = self.travel(a, e)
        # The powered pull is along the conveyor. Its arc can end farther from
        # the robot before the left arm brings the carton inward on the table.
        require(q[e["off_i"], -6] - q[e["pull_i"], -6] > 0.40, "insufficient powered draw")
        require(x[-1] < min(x[0], x[e["push_i"]]), "missing net inward stroke")
        require(abs(q[e["off_i"], -6] - 0.47) < 0.13, "not near centre before release")
        bounds = footprint(q, *deck_bounds(m), self.overhang_limit_m)
        require(bounds["minimum_margin_mm"] >= 1000 * TABLE_RESERVE_M, "insufficient deck reserve")
        yaw = (a["yaw"][-1] - self.target_yaw_deg + 90) % 180 - 90
        require(abs(yaw) < self.angle_tolerance_deg, f"final yaw {yaw:.3f} deg")
        require(a["tilt"].max() < 0.15 and a["supported"][-1], "carton tilted or unsupported")
        require(
            np.max(abs(q[-round(1 / episode.dt) :, -7:] - q[-1, -7:])) < 0.0001, "unstable finish"
        )
        require(
            np.isfinite(q).all()
            and np.isfinite(a["ctrl"]).all()
            and np.isfinite(a["qvel"]).all()
            and abs(a["qvel"][:, AJ]).max() < 3.1416,
            "nonfinite states or excessive joint speed",
        )
        return dict(
            **bounds,
            approach_mm=1000 * (x[0] - x[-1]),
            **travel,
            side_approach_mm=1000 * (x[e["push_i"]] - x[-1]),
            final_yaw_deg=yaw,
        )


def trial(folder, seed, setup):
    """Record independent integration of the whole command stream from Home."""
    import cv2

    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=True)
    start, s = draw(seed, setup)
    info = {
        "seed": seed,
        "pose_seed": None,
        "start": asdict(start),
        "motion": asdict(s),
        "label_face": setup.label,
        "grip_face": setup.grip,
        "route": setup.route,
        "setup": asdict(setup),
        "dt": DT,
        "checks": {},
        "failures": [],
        "transport_mode": "sealed_arc",
        "success": False,
    }
    m = varied.prepare(start, folder / "scene.xml", setup.label, physics_seed=dynamics.seed(seed, 10))
    info.update(dynamics.metadata(m))
    print(folder.name, "seed", seed, flush=True)
    try:
        policy = Sweep(m, start, s, setup)
        cmd, valves = policy.finish()
        ev = policy.events
        info.update(planned_motion=asdict(policy.plan), transitions=policy.transitions, events=ev)
        save(folder / "detection.json", policy.detect.trace)
        if policy.failure:
            raise ValueError(policy.failure)
    except ValueError as exc:
        info["failures"].append("planning: " + str(exc))
        save(folder / "summary.json", info)
        return info
    a, engine = record(m, cmd, valves)
    info.update(
        cv.measured(m, a, ev, setup),
        duration_s=a["time"][-1],
        samples=len(cmd),
        peak_tension_N=engine.peak_tension_N,
        peak_shear_N=engine.peak_shear_N,
        peak_powered_utilization=engine.peak_powered_utilization,
        breaks=engine.breaks,
        vented=engine.vented,
        unexpected={str(k): v for k, v in a["unexpected"].items()},
    )
    margins = deck_margins(a["qpos"], *deck_bounds(m))
    np.savez_compressed(folder / "table_margins.npz", margins_m=margins)
    closest = margins.min(axis=1)
    info["table"] = {
        "hard_limit_mm": 1000 * MAX_OVERHANG_M,
        "required_reserve_mm": 1000 * TABLE_RESERVE_M,
        "minimum_margin_mm": 1000 * closest.min(),
        "step": int(closest.argmin()),
        "final_margin_mm": 1000 * closest[-1],
        "max_overhang_mm": max(0.0, -1000 * closest.min()),
        "outside_steps": int((closest < 0).sum()),
        "edges_mm": dict(zip(("-X", "-Y", "+X", "+Y"), 1000 * margins.min(axis=0))),
    }
    if engine.breaks or engine.peak_powered_utilization > 1.0:
        info["failures"].append("overload")
    rules = SealedSweep(setup=setup)
    ep = Episode(m, a, ev)
    for check in rules.rules(rules.loaded, rules.optical, rules.approach).checks:
        try:
            info["checks"][check.__name__] = check(ep)
        except ValueError as exc:
            info["failures"].append(check.__name__ + ": " + str(exc))
    for checkpoint in info["transitions"]:
        j = checkpoint["step"]
        np.testing.assert_allclose(a["qpos"][j, -7:-5], checkpoint["pose"][:2], atol=1e-9, rtol=0)
    info["success"] = not info["failures"]
    del a["unexpected"]
    archive(folder, a)
    save(folder / "summary.json", info)
    return info
