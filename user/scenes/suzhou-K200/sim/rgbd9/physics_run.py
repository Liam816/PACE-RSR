"""K200 measured cartons. Right-arm acquisition on a long panel, turn and release."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import physics
from build import AJ, DT, TABLE, D, vec
from constraints.core import ContactLog
from constraints.turn_box import deck_bounds
from motion import goal, smooth
from rgbd9 import assets
from turn_box import arms, heavy, scene
from turn_box.varied import at_wrist


@dataclass(frozen=True)
class Plan:
    x: float = 1.389
    y: float = -0.065
    phi: float = -65.0
    draw: float = 0.006
    offset: float = -0.045
    dip: float = 9.0
    preload: float = 0.014
    wrist: float = 16.0
    lead: float = 0.4
    end_x: float = 1.28
    end_y: float = 0.49
    end_phi: float = 3.6

    def pose(self, half):
        # Scan front is -Y. At end, the inward normal points along world +X.
        yaw = np.deg2rad(self.phi - 90) * 0.5
        return np.array([self.x, self.y, TABLE + half[2] + 0.00005, np.cos(yaw), 0.0, 0.0, np.sin(yaw)])


def plan_for(i, half):
    # For the widest two cartons a diagonal sweep across the roller rail
    # would leave insufficient space. Start further along the deck. The
    # lowest panel (#9) also calls for a shorter reach at the end.
    wide = i in (2, 6)
    low = i == 9
    # In degrees, pre-compensate the measured loaded yaw lag per carton.
    finish = (3.27, 5.0, 3.9, 4.25, 3.6, 5.0, 3.2, 3.6, 3.9)
    return Plan(
        x=1.392 if wide else (1.383 if low else 1.389),
        y=0.038 if wide or low else -0.065,
        phi=-39 if wide else (-45 if low else -65),
        lead=-0.2 if wide else 0.4,
        end_x=(1.088 if low else 1.103) + half[1],
        end_y=0.497 if wide else 0.49,
        end_phi=finish[i - 1],
    )


def commands(m, half, plan):
    """Retarget the heavy side grip with the true face distance and height."""
    s = plan
    z = TABLE + min(0.131, half[2] + 0.010)
    p = arms.Segment(m, q0=arms.READY.copy())
    p.joint(0.20, p.q0.copy())
    p.joint(1.37, np.deg2rad([-18, -41, 12, -81, -97, 4, 11]))

    def target(x, y, phi, gap, height=z):
        c, t = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
        reach = half[1] - 0.0009 + gap
        return goal(
            x - reach * c - s.offset * t, y - reach * t + s.offset * c, phi, height=height, dip=s.dip
        )

    high = target(s.x, s.y, s.phi, 0.113, 1.186)
    p.joint(2.32, p.ik.fit(arms.PRE_JOINTS, high))
    p.at(3.05, target(s.x, s.y, s.phi, 0.090, z + 0.127))
    pull = 5.72
    for t in np.linspace(3.92, pull, 181):
        gap = 0.052 * (1.0 - smooth((t - 3.92) / 1.35)) - s.preload * smooth((t - 5.089) / 0.16)
        x = s.x - s.draw * smooth((t - 5.085) / 0.27)
        p.at(t, target(x, s.y, s.phi, gap))

    q0 = p.knots[-1][1][4]
    end = pull + 4.4
    for f in np.linspace(0.0, 1.0, 221)[1:]:
        u = arms.joint_roll(f, 1.0, 0.32)
        y = s.y + (s.end_y - s.y) * (u - 0.145 * u * (1 - u))
        phi = s.phi + (s.end_phi - s.phi) * (u + s.lead * u * (1 - u))
        w = smooth((u - 0.29) / 0.71)
        x = (s.x - s.draw) * (1.0 - w) + s.end_x * w
        pose = target(x, y, phi, -s.preload)
        at_wrist(p, pull + (end - pull) * f, pose, q0 - np.deg2rad(s.wrist) * u)
    off = end + 0.16
    p.arc(off, lambda u: pose, 8)
    base, plate = pose
    for sec in np.arange(0.02, arms.PEEL + 0.001, 0.02):
        vent = smooth(sec / 0.56)
        away = smooth((sec - 0.56) / 1.25)
        theta = np.deg2rad(
            5 * arms.joint_roll(sec, 0.56, 0.12) + 26 * arms.joint_roll(sec - 0.56, 1.50, 0.38)
        )
        extension = (
            s.preload * vent
            + 0.005 * smooth((sec - 0.32) / 0.22)
            + 0.0403 * (np.sin(theta) - np.sin(np.deg2rad(5)) * vent)
        )
        xyz = base + plate @ [-extension - 0.032 * away, -0.002 * vent - 0.030 * away, 0]
        p.at(off + sec, (xyz, plate @ Rotation.from_euler("z", -theta).as_matrix()))
    p.joint(off + 3.75, np.deg2rad([-22, -50, -15, -93, -130, 16, -13]))
    p.joint(off + 5.32, np.deg2rad([-4, -43, -9, -111, -111, -3, -6]))
    p.home(off + arms.RETRACT)
    times = arms.times(off + arms.RETRACT + 0.25)
    desired = np.tile(scene.HOME, (len(times), 1))
    desired[:, 7:] = p.curve(times)
    ctrl = arms.feed(m, desired)
    events = {
        "approach_i": 200,
        "on_i": 4540,
        "pull_i": round(pull / DT),
        "handoff_i": round(end / DT),
        "off_i": round(off / DT),
        "peel_end_i": round((off + arms.PEEL) / DT),
        "ready_i": round((off + arms.RETRACT) / DT),
    }
    return ctrl, events


def prepare(i, plan, path):
    root = heavy.apply(scene.calibrated_scene())
    half = assets.apply(root, i)
    for geom in root.iter("geom"):
        if geom.get("name", "").startswith("cup_"):
            geom.set("friction", "1.05 .002 .0001")
    pose = plan.pose(half)
    box = root.find(".//body[@name='carton']")
    box.set("pos", vec(pose[:3]))
    box.set("quat", vec(pose[3:]))
    key = root.find("keyframe/key")
    key.set("name", "ready")
    q = np.fromstring(key.get("qpos"), sep=" ")
    q[AJ[7:]] = arms.READY
    q[-7:] = pose
    key.set("qpos", vec(q))
    key.set("ctrl", vec(q[AJ]))
    return scene.compile_scene(root, path)


def simulate(m, half, plan):
    ctrl, events = commands(m, half, plan)
    valves = np.zeros((len(ctrl), 2), bool)
    valves[events["on_i"] : events["off_i"], 1] = True
    a, e = integrate(m, half, ctrl, valves)
    return a, e, events


def integrate(m, half, ctrl, valves):
    e = heavy.Engine(m, ctrl, half=half)
    observer = ContactLog(m, len(ctrl))
    a = physics.record(m, ctrl, verbose=False, engine=e, valve_commands=valves, observe=observer)
    a.update(observer.data)
    return a, e


def assess(i, m, a, e, ev, plan):
    # Use the actual size and orientation for every sample, including the
    # small roll/pitch variation during contact. Check the visual AABB as
    # well. It conservatively encloses every triangle of the visible mesh.
    meta = assets.meta(i)
    half = assets.half(i)
    q = a["qpos"]
    rot = Rotation.from_quat(np.roll(q[:, -4:], -1, axis=1)).as_matrix()
    center, width = deck_bounds(m)
    delta = q[:, -7:-5] - center
    collision_edge = width - abs(delta) - abs(rot[:, :2]) @ half
    bounds = np.asarray(meta["visual_bounds_m"])
    visual_edge = (
        width
        - abs(delta + rot[:, :2] @ bounds.mean(0))
        - abs(rot[:, :2]) @ (np.ptp(bounds, axis=0) / 2)
    )
    bottom = q[:, -5] - abs(rot[:, 2]) @ half - TABLE
    seals = a["sealed"][:, 1].sum(1)
    start = ev["pull_i"] - 160
    stop = ev["off_i"]
    active = np.flatnonzero(seals)
    hand = np.flatnonzero(a["touch"][:, 1])
    limits = m.jnt_range[AJ]
    speed = abs(a["qvel"][:, AJ]).max()
    margin = min(np.minimum(v - limits[:, 0], limits[:, 1] - v).min() for v in (q[:, AJ], a["ctrl"]))
    checks = {
        "finite": all(np.isfinite(a[k]).all() for k in ["qpos", "qvel", "ctrl", "time"]),
        "free_box": m.joint("carton_free").type[0] == mj.mjtJoint.mjJNT_FREE,
        "side_only": a["side_cos"].min() > 0.995
        and a["seal_side"].all()
        and a["edge_clearance"].min() > 0,
        "no_unexpected_contacts": not a["unexpected"]
        and not a["touch"][:, 0].any()
        and hand.size > 0
        and hand[0] >= ev["on_i"]
        and hand[-1] < ev["peel_end_i"],
        "held": seals[start:stop].min() >= heavy.MIN_SEALS
        and not e.breaks
        and e.peak_powered_utilization <= 1.0,
        "released": active.size > 0
        and stop < active[-1] < ev["peel_end_i"]
        and not a["valves"][stop:].any(),
        "deck": collision_edge.min() > 0.002
        and visual_edge.min() > 0.002
        and abs(bottom).max() < 0.0005,
        "stable": a["tilt"].max() < 0.15 and abs(q[-1, -7:] - q[-501, -7:]).max() < 1.0e-5,
        "turn": (a["yaw"][-1] - a["yaw"][0]) > 35.0
        and abs(a["yaw"][-1]) < 0.5
        and q[-1, -6] - q[0, -6] > 0.40,
        "returned": abs(q[-1, AJ] - m.key_ctrl[0]).max() < 1.0e-5,
        "joint_limits": margin > 0 and speed < 3.1416,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return {
        "success": all(checks.values()),
        "task": "right_arm_side_turn_release",
        "scan": meta,
        "checks": checks,
        "initial_pose": q[0, -7:].tolist(),
        "final_pose": q[-1, -7:].tolist(),
        "mass_kg": float(m.body_mass[e.box]),
        "mass_source": "assumed uniform load, turn_box.heavy",
        "duration_s": float(a["time"][-1]),
        "step_s": DT,
        "steps": len(q) - 1,
        "plan": asdict(plan),
        "events": ev,
        "grip_face": "-Y",
        "turn_deg": float(a["yaw"][-1] - a["yaw"][0]),
        "end_face_angle_deg": float(a["yaw"][-1]),
        "transfer_y_mm": float(1000 * (q[-1, -6] - q[0, -6])),
        "min_transport_seals": int(seals[start:stop].min()),
        "peak_powered_utilization": e.peak_powered_utilization,
        "first_seal_tick": int(active[0]) if active.size else None,
        "last_seal_tick": int(active[-1]) if active.size else None,
        "min_collision_margin_mm": float(1000 * collision_edge.min()),
        "min_visual_margin_mm": float(1000 * visual_edge.min()),
        "max_abs_bottom_gap_mm": float(1000 * abs(bottom).max()),
        "max_tilt_deg": float(a["tilt"].max()),
        "max_joint_speed_rad_s": float(speed),
        "joint_margin_rad": float(margin),
        "unexpected": [str(k) for k in a["unexpected"]],
        "seal_breaks": e.breaks,
    }


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run(task):
    i, out = task
    dest = out / f"{i:02d}"
    dest.mkdir(parents=True, exist_ok=False)
    half = assets.half(i)
    plan = plan_for(i, half)
    m = prepare(i, plan, dest / "scene.xml")
    np.testing.assert_allclose(m.geom("carton_collision").size, half, atol=1e-9)
    a, e, ev = simulate(m, half, plan)
    report = assess(i, m, a, e, ev, plan)
    del a["unexpected"]
    np.savez_compressed(dest / "trajectory.npz", **a)
    report["sha256"] = {
        name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
        for name in ("scene.xml", "trajectory.npz")
    }
    save(dest / "summary.json", report)
    print(
        i,
        report["success"],
        report["turn_deg"],
        report["min_transport_seals"],
        report["min_visual_margin_mm"],
        [k for k, v in report["checks"].items() if not v],
        flush=True,
    )
    return report


def replay(task):
    """Re-integrate saved controls and compare every archived array."""
    i, out = task
    folder = out / f"{i:02d}"
    summary = json.loads((folder / "summary.json").read_text())
    for filename in ["scene.xml", "trajectory.npz"]:
        if summary["sha256"][filename] != hashlib.sha256((folder / filename).read_bytes()).hexdigest():
            raise ValueError(f"Archive checksum mismatch for {folder / filename}")
    m = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    half = m.geom("carton_collision").size.copy()
    np.testing.assert_allclose(half, assets.half(i), atol=1e-9)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as saved:
        a, e = integrate(m, half, saved["ctrl"], saved["valves"])
        checks = assess(i, m, a, e, summary["events"], Plan(**summary["plan"]))
        del a["unexpected"]
        if set(saved.files) != set(a):
            raise ValueError(f"Trajectory fields have changed in {folder}")
        fields = [k for k in saved.files if np.array_equal(a[k], saved[k])]
        result = {
            "index": i,
            "scan": summary["scan"]["id"],
            "samples": len(a["time"]),
            "success": len(fields) == len(a) and checks["success"],
            "matching_fields": fields,
            "max_abs_qpos_error": float(abs(a["qpos"] - saved["qpos"]).max()),
        }
        print(i, result["success"], len(fields), result["max_abs_qpos_error"], flush=True)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=D / "results/rgbd9")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Re-integrate an existing archive from controls and valve commands",
    )
    args = p.parse_args()
    tasks = [(i, args.folder) for i in range(1, 10)]
    if not args.verify and any((out / f"{i:02d}").exists() for i, out in tasks):
        p.error("An episode folder exists. Use --verify or specify a new --folder.")
    with ProcessPoolExecutor(args.jobs) as pool:
        reports = list(pool.map(replay if args.verify else run, tasks))
    ok = all(item["success"] for item in reports)
    report_name = "replay.json" if args.verify else "batch.json"
    save(args.folder / report_name, {"passed": ok, "episodes": reports})
    if not ok:
        raise SystemExit(f"Physics checks failed. See {report_name}")
