"""Dual-arm transfer with a calibrated short-side grasp, passive turn and squaring."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import AJ, DT, TABLE, D, vec
from constraints.turn_box import deck_bounds
from motion import goal, smooth
from preferences import LEGACY_ALIGNMENT, final_alignment
from rgbd9 import assets
from turn_box import arms, heavy, scene, dynamics, leak
from turn_box.varied import at_wrist, command


@dataclass(frozen=True)
class Pick:
    x: float
    y: float
    phi: float
    offset: float = -0.035
    dip: float = 13.0
    z: float = 0.125
    preload: float = 0.014
    draw: float = 0.012
    wrist: float = 16.0
    flip: float = 170.0
    mid: float = 1.394
    end_x: float = 1.373
    end_y: float = 0.55
    end_phi: float = 6.0
    delay: float = 0.30
    turn_end: float = 0.98
    bump: float = 0.0
    bump_at: float = 0.63
    duration: float = 5.35

    def pose(self, half):
        a = np.deg2rad(self.phi / 2)
        return [self.x, self.y, TABLE + half[2] + 0.00005, np.cos(a), 0.0, 0.0, np.sin(a)]


def sample(i, seed=2468):
    from .infeed import sample as draw
    return draw(i, seed)


def base_pick(i, seed=2468):
    """Jitter a size-specific roller placement and wrist flip.

    The infeed sampler replaces the start for straight and clockwise entries.
    All seeds are subject to the same contact, clearance and label checks.
    """
    r = np.random.default_rng([seed, i])
    x, y, a = (
        (1.35, -0.47, -70),
        (1.385, -0.468, -68),
        (1.36, -0.398, -68),
        (1.385, -0.290, -72),
        (1.35, -0.247, -75),
        (1.392, -0.365, -69),
        (1.353, -0.188, -64),
        (1.362, -0.51, -73),
        (1.376, -0.31, -70),
    )[i - 1]
    x, y, a = np.array([x, y, a]) + r.uniform([-0.003, -0.018, -1.0], [0.003, 0.018, 1.0])
    h = assets.half(i)
    return Pick(
        float(x),
        float(y),
        float(a),
        flip=r.uniform(168.2, 171.8),
        z=min(0.140, h[2] + 0.007),
        end_x={2: 1.339, 3: 1.32, 4: 1.30, 5: 1.32, 6: 1.339, 8: 1.3, 9: 1.339}.get(
            i, min(1.373, 1.105 + h[0])
        ),
        end_y={1: 0.505, 7: 0.505, 2: 0.61, 6: 0.61, 9: 0.709}.get(i, 0.578),
        mid={2: 1.3898, 6: 1.3888, 9: 1.387, 7: 1.351}.get(i, 1.375),
        delay=0.17,
        offset={2: -0.068, 3: -0.016, 4: -0.003, 6: -0.078}.get(i, -0.035),
        bump=-0.012 if i in (2, 6) else 0.0,
        bump_at=0.721,
    )


def model(i, p, path=None, face="+Y", *, physics_seed=None, recovery_mode=None):
    """Build the full station on disk, or a collision-only model for IK tests."""
    root = heavy.apply(scene.calibrated_scene())
    half = assets.apply(root, i)
    # The high-grip rubber assumption is shared with the RGB-D pilot.
    # heavy.Engine caps the vacuum load model's friction separately at .69.
    for geom in root.iter("geom"):
        if geom.get("name", "").startswith("cup_"):
            geom.set("friction", "1.05 .002 .0001")
    dynamics.apply(root, physics_seed)
    leak.apply(root, recovery_mode, physics_seed, p)
    pose = p.pose(half)
    box = root.find(".//body[@name='carton']")
    box.set("pos", vec(pose[:3]))
    box.set("quat", vec(pose[3:]))
    key = root.find("keyframe/key")
    q = np.fromstring(key.get("qpos"), sep=" ")
    q[-7:] = pose
    key.set("qpos", vec(q))
    if path is None:
        for parent in root.iter():
            for g in parent.findall("geom[@group='1']"):
                parent.remove(g)
        asset = root.find("asset")
        for tag in ("material", "texture", "skin", "mesh"):
            for e in asset.findall(tag):
                if tag != "mesh" or not root.findall(f".//geom[@mesh='{e.get('name')}']"):
                    asset.remove(e)
        import xml.etree.ElementTree as ET

        root.find("compiler").set("assetdir", str(D) + "/")
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    from . import labels

    labels.apply(root, i, face=face)
    return scene.compile_scene(root, path)


def sweep(s,u):
    y = s.y + (s.end_y - s.y) * u
    v = arms.joint_roll((u - s.delay) / (s.turn_end - s.delay), 1.0, 0.23)
    phi = s.phi + (s.end_phi - s.phi) * v
    x0 = s.x - s.draw
    x = (
        x0
        + (s.mid - x0) * smooth(u / 0.48)
        + (s.end_x - s.mid) * smooth((u - 0.705) / 0.295 if s.end_y > 0.56 else (u - 0.62) / 0.38)
        + s.bump * np.exp(-(((u - s.bump_at) / 0.09) ** 2))
    )
    return x,y,phi


def withdraw(p,s,pose,off):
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
    p.joint(off + arms.RETRACT, arms.READY)


def pickup(m, s):
    half = m.geom("carton_collision").size
    z = TABLE + s.z
    rolled = scene.HOME[7:].copy()
    rolled[4] -= np.radians(s.flip)
    p = arms.Segment(m, q0=rolled)
    p.knots[0] = (arms.APPROACH, rolled)
    p.joint(9.1, np.deg2rad([-18, -41, 12, -81, -97, 4, 11]))

    def target(x, y, phi, gap, height=z):
        c, t = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
        reach = half[0] - 0.0009 + gap
        return goal(
            x - reach * c - s.offset * t, y - reach * t + s.offset * c, phi, height=height, dip=s.dip
        )

    high = target(s.x, s.y, s.phi, 0.098, 1.172)
    p.joint(10.1, p.ik.fit(arms.PRE_JOINTS, high))
    p.at(10.86, target(s.x, s.y, s.phi, 0.078, z + 0.123))
    pull = 13.54
    for t in np.linspace(11.62, pull, 147):
        gap = 0.052 * (1.0 - smooth((t - 11.62) / 1.35)) - s.preload * smooth((t - 12.789) / 0.16)
        x = s.x - s.draw * smooth((t - 12.785) / 0.27)
        p.at(t, target(x, s.y, s.phi, gap))
    q0 = p.knots[-1][1][4]
    end = pull + s.duration
    for f in np.linspace(0.0, 1.0, 190)[1:]:
        u = arms.joint_roll(f, 1.0, 0.25)
        x, y, phi = sweep(s,u)
        pose = target(x, y, phi, -s.preload)
        at_wrist(p, pull + (end - pull) * f, pose, q0 - np.deg2rad(s.wrist) * u)
    off = end + 0.16
    withdraw(p,s,pose,off)
    cmd = arms.control(m, p, True)
    events = {
        "turn_end_i": 7360,
        "approach_i": 7900,
        "on_i": 12240,
        "pull_i": round(pull / DT),
        "handoff_i": round(end / DT),
        "off_i": round(off / DT),
        "peel_end_i": round((off + arms.PEEL) / DT),
        "ready_i": round((off + arms.RETRACT) / DT),
        "reorient_i": round((off + arms.RETRACT + 0.22) / DT),
        "flip_back_end_i": len(cmd) - 301,
        "push_i": len(cmd),
    }
    return cmd, events


def left(
    m,
    x,
    y,
    a,
    *,
    dx=0.0,
    dy=0.185,
    b=48.0,
    over=0.07,
    joint=0.0,
    z=0.15,
    tilt=23.0,
    curve=0.0,
    shift=0.0,
    nudge=0.0,
    sideways=False,
):
    A, B, _H = m.geom("carton_collision").size
    if sideways:
        A, B = B, A
    p = arms.Segment(m, "L")
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)

    def target(u, gap):
        angle = a + (b - a) * u
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        px = (
            x
            + nudge * np.exp(-(((u - 0.56) / 0.13) ** 2))
            + dx * u
            + curve * np.sin(np.pi * u)
            + shift * smooth((u - 0.68) / 0.32)
            - (A + over) * c
            - B * s
        )
        py = y - dy * u - (A + over) * s + B * c
        yaw = 0.1 * angle - 82.4 + joint
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return goal(
            px - (gap + 0.012) * nx,
            py - (gap + 0.012) * ny,
            yaw,
            hand="L",
            height=TABLE + z,
            dip=tilt,
            invert=True,
        )

    pos, rot = target(0.0, 0.085)
    p.at(2.9, (pos + [0, 0, 0.155], rot))
    p.at(4.0, target(0.0, 0.048))
    p.arc(4.8, lambda u: target(0.0, 0.048 * (1.0 - u)), 24)
    for f in np.linspace(0.01, 1.0, 100):
        p.at(4.8 + 4.0 * f, target(arms.joint_roll(f, 1.0, 0.13), 0.0))
    back = 10.0
    p.arc(back, lambda u: target(1.0, 0.08 * u), 24)
    p.joint(back + 2.1, ready)
    p.home(back + 4.6)
    return p, back


def second(
    m,
    x,
    y,
    a,
    *,
    dx=-0.018,
    dy=0.101,
    b=75.0,
    over=0.048,
    drift=0.013,
    z=0.139,
    tilt=26.0,
    alpha=-93.0,
    beta=-105.0,
    load=0.012,
    sideways=False,
):
    A, B, _H = m.geom("carton_collision").size
    if sideways:
        A, B = B, A
    p = arms.Segment(m, "L")
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)

    def target(u, gap):
        angle = a + (b - a) * u
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        px = x - over + dx * u + drift * np.sin(np.pi * u) + A * c - B * s
        py = y - dy * u + A * s + B * c
        yaw = alpha + (beta - alpha) * u
        nx, ny = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return goal(
            px + (load - gap) * nx,
            py + (load - gap) * ny - over * np.tan(np.deg2rad(90 + yaw)),
            yaw,
            hand="L",
            height=TABLE + z,
            dip=tilt,
            invert=True,
        )

    pos, rot = target(0.0, 0.095)
    p.at(2.9, (pos + [-0.065, 0, 0.15], rot))
    p.at(3.96, target(0.0, 0.045))
    for f in np.linspace(0.005, 1.0, 200):
        u = arms.joint_roll(f, 1.0, 0.20) * 1.19 - 0.19
        p.at(4.0 + 4.0 * f, target(max(0.0, u), max(0.0, -u) * 0.235))
    back = 9.2
    p.arc(back, lambda u: target(1.0, 0.08 * u), 24)
    p.joint(back + 2.1, ready)
    p.home(back + 4.6)
    return p, back


def first_plan(i):
    if i == 6:
        return {
            "dx": -0.091,
            "curve": 0.0609,
            "nudge": 0.00013,
            "b": 68.0,
            "over": 0.085,
            "dy": 0.165,
            "joint": -4.0,
            "tilt": 24.0,
            "z": 0.206,
        }
    if i in (3, 5):
        return {
            "dx": -0.084 if i == 3 else -0.108,
            "curve": 0.061 if i == 3 else 0.053,
            "b": 73.0 if i == 3 else 70.0,
            "over": 0.07,
            "dy": 0.163,
            "joint": -5.0,
            "tilt": 25.0,
            "z": 0.217,
        }
    if i == 2:
        return {
            "dx": -0.090,
            "curve": 0.058,
            "b": 68.0,
            "over": 0.085,
            "dy": 0.165,
            "joint": -4.0,
            "tilt": 24.0,
            "z": 0.206,
        }
    if i in (4, 8):
        return {
            "dx": -0.03 if i == 4 else -0.061,
            "curve": 0.056 if i == 4 else 0.052,
            "dy": 0.161,
            "b": 68.0,
            "over": 0.075,
            "z": 0.187,
            "tilt": 25.0,
            "joint": -4.0,
        }
    return {
        "dx": -0.07 if i == 1 else -0.06,
        "curve": 0.009,
        "dy": 0.135,
        "b": 66.0,
        "over": 0.056,
        "z": 0.151,
        "tilt": 26.0,
    }


def second_plan(i):
    if i == 9:
        return {
            "z": 0.187,
            "alpha": -81.0,
            "beta": -104.0,
            "over": 0.109,
            "tilt": 27.0,
            "dx": -0.110,
            "b": 80.0,
            "dy": 0.196,
            "load": 0.017,
            "drift": 0.071,
        }
    if i == 5:
        return {
            "dx": 0.03,
            "drift": 0.03,
            "b": 99.0,
            "over": 0.085,
            "dy": 0.135,
            "alpha": -83.0,
            "beta": -105.0,
            "tilt": 22.0,
            "z": 0.255,
            "load": 0.025,
        }
    if i == 3:
        return {
            "dx": 0.01,
            "drift": 0.0,
            "b": 94.0,
            "over": 0.076,
            "dy": 0.122,
            "alpha": -84.0,
            "beta": -103.0,
            "tilt": 23.0,
            "z": 0.254,
            "load": 0.021,
        }
    if i == 4:
        return {
            "dx": 0.073,
            "drift": 0.015,
            "b": 94.0,
            "over": 0.068,
            "dy": 0.115,
            "alpha": -84.0,
            "beta": -103.0,
            "tilt": 23.0,
            "z": 0.254,
            "load": 0.021,
        }
    if i == 8:
        return {
            "dx": -0.024,
            "dy": 0.11,
            "b": 82.0,
            "over": 0.073,
            "drift": 0.006,
            "z": 0.247,
            "tilt": 23.0,
            "alpha": -86.0,
            "beta": -102.0,
            "load": 0.016,
        }
    return {"over": 0.069, "alpha": -83.0, "beta": -101.0, "tilt": 30.0, "z": 0.165, "dx": -0.055}


def measure_pose(q):
    return tuple(
        float(v)
        for v in (*q[-7:-5], Rotation.from_quat(np.roll(q[-4:], -1)).as_euler("ZYX", degrees=True)[0])
    )


def generate(m, i, s, face="+Y", *, guard=None, feedback=True, journal=None):
    """Choose joint controls from state at each rest. Never set the free joint."""
    from . import full_square, turns, return_turn

    cmd, ev = pickup(m, s)
    engine = heavy.Engine(m, cmd, half=m.geom("carton_collision").size)
    poses = []
    path = ["push_i", "corner_i"]
    if face == "-X":
        path = ["push_i"]
    elif face == "+X":
        path += ["relay_i", "repush_i", "recorner_i"]
    elif face == "-Y":
        path = ["push_i", "relay_i", "repush_i"]
    from turn_box.feedback import Servo
    from . import labels
    alignment = final_alignment()
    ev["final_alignment"] = alignment.snapshot()
    servo = Servo(engine, ev, guard, center_y=lambda x,a: labels.center_y(i,x,a,face)) if feedback else None
    if journal is not None:
        journal.update(events=ev,engine=engine)
    if engine.profile:
        from turn_box.suction_servo import Pull
        if not servo:
            raise ValueError("Suction recovery requires feedback")
        ev['suction_recovery'] = dict(mode=engine.profile.mode, profile=engine.profile.snapshot(),
                                      target_yaw_deg=s.end_phi, probes=[], observations=[])
        cmd = Pull(servo, s).control()
    for stage in path + ["square_i"]:
        while engine.i < len(cmd):
            engine.step((False, ev["on_i"] <= engine.i < ev["off_i"]))
            if guard is not None and (engine.i % 10 == 0 or (engine.breaks and not engine.profile)):
                guard(engine, ev)
        pose = servo.observe().tolist() if servo else measure_pose(engine.d.qpos)
        poses.append(pose)
        print(f"{i:02d} {stage}", pose, flush=True)
        ev[stage] = len(cmd)
        if (servo and face == "-X" and stage == "push_i" and
                (pose[1] <= .482 or alignment.accepts(*labels.alignment_errors(i,*pose,face)))):
            # Wait here for a second observation without manufacturing a left push.
            engine.cmd = np.vstack((cmd,np.tile(scene.HOME,(200,1))))
            cmd = engine.cmd
            continue
        if stage == "square_i":
            # A physical handover can proceed only when the scanned label
            # has come into view on the calibrated head camera.
            if mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "carton_visual") >= 0:
                from .sequence import panel

                view = panel(i, m, engine.d.qpos, face)
                if not (view["visible"] >= 0.70 and abs(view["facing_deg"]) < 45.0):
                    raise ValueError(f"Carton {i:02d}: label not facing head before squaring: {view}")
            if servo:
                yaw = labels.panels.YAW[face]
                goal = (labels.center_y(i,pose[0],pose[2],face),yaw)
                if servo.finish_if_stable(goal):
                    cmd = engine.cmd
                    break
            if face == "-X":
                addition, local = turns.square_near(m,i,pose,slipped="suction_recovery" in ev and not ev["suction_recovery"]["probes"])
            elif face == "-Y":
                addition, local = return_turn.square_clockwise(m,i,pose)
            elif face == "+X":
                addition, local = turns.square_far(m, i, pose)
            else:
                addition, local = full_square.square(m, i, *pose)
            ev.update({k: v + len(cmd) for k, v in local.items()})
            ev["lock_i"] = ev["return_start_i"] - 120
            ev["center_i"] = ev["return_start_i"] - 1200
        elif face == "-Y":
            addition = return_turn.clockwise(m,i,pose,stage)
        elif face == "-X":
            addition = turns.nearing(m, i, pose, adaptive=feedback)
        elif stage not in ("push_i","corner_i"):
            addition = turns.extend(m, i, pose, stage)
        elif i == 9 and stage == "push_i":
            from . import full_thin

            p, _ = full_thin.first(m, i, *pose)
            addition = command(m, p)
        elif stage == "corner_i" and i in (2, 6):
            addition, local = full_square.second_large(m, i, *pose)
            ev.update({k: v + len(cmd) for k, v in local.items()})
        elif stage == "push_i":
            p, _ = left(m, *pose, **first_plan(i))
            addition = command(m, p)
        else:
            p, _ = second(m, *pose, **second_plan(i))
            addition = command(m, p)
        if servo:
            if stage == "square_i":
                ev.update(servo.drive(addition,stage,1,goal=goal,back=local["return_start_i"]))
                x,_,a = servo.observe()
                target = labels.center_y(i,x,a,face)
                servo.recover((target,yaw),m.geom('carton_collision').size[int(yaw%180==0)])
            elif stage=="corner_i" and i in (2,6):
                for name, hand, part in zip(("corner_i","relay_i","repush_i"),(0,1,0),
                        np.split(addition,[local["relay_i"], local["repush_i"]]),strict=True):
                    ev[name] = engine.i
                    servo.drive(part,name,hand)
            else:
                servo.drive(addition,stage,int(stage=="relay_i"))
            cmd = engine.cmd
        else:
            cmd = np.concatenate((cmd, addition))
            engine.cmd = cmd
    valves = np.zeros((len(cmd), 2), bool)
    valves[ev["on_i"] : ev["off_i"], 1] = True
    return cmd, valves, ev, poses


def audit(m, i, s, a, e, ev, poses, seed, face="+Y"):
    from dataclasses import asdict

    from turn_box.approach_check import check_approach
    from turn_box.collect_varied import correction

    from . import labels

    half = assets.half(i)
    meta = assets.meta(i)
    q = a["qpos"]
    rot = Rotation.from_quat(np.roll(q[:, -4:], -1, axis=1)).as_matrix()
    center, width = deck_bounds(m)
    delta = q[:, -7:-5] - center
    edge = width - abs(delta) - abs(rot[:, :2]) @ half
    bounds = np.array(meta["visual_bounds_m"])
    offset = bounds.mean(0)
    if i in labels.FLIP:
        offset[:2] *= -1
    visible = width - abs(delta + rot[:, :2] @ offset) - abs(rot[:, :2]) @ (np.ptp(bounds, axis=0) / 2)
    # Loose corners of the visual AABB can extend beyond the actual
    # scan. Refine near-boundary cases with the exact triangle support.
    method = "oriented_visual_bounds"
    if visible.min() < 0.002:
        from scipy.spatial import ConvexHull

        v = labels._mesh(i)[0]
        v = v[ConvexHull(v).vertices].T
        method = "visual_mesh_hull"
        for j in range(0, len(q), 512):
            ids = slice(j, j + 512)
            pts = rot[ids, :2] @ v + delta[ids, :, None]
            visible[ids] = width - abs(pts).max(-1)
    bottom = q[:, -5] - abs(rot[:, 2]) @ half - TABLE
    n = a["sealed"][:, 1].sum(1)
    pull, off = ev["pull_i"], ev["off_i"]
    lock = ev["lock_i"]
    final = measure_pose(q[-1])
    dy, error = labels.alignment_errors(i, *final, face)
    alignment = final_alignment(ev) if 'final_alignment' in ev else LEGACY_ALIGNMENT
    lo, hi = m.jnt_range[AJ].T
    margin = min(np.minimum(p - lo, hi - p).min() for p in [q[:, AJ], a["ctrl"]])
    residual, controlled = correction(a, ev)
    rebound = 1000 * (residual - np.minimum.accumulate(residual)).max()
    angle = a["yaw"]
    speed = abs(a["qvel"][:, AJ]).max()
    approach = (check_approach(m, q, ev["square_i"], enforce=False)
                if ev.get("termination") != "already_stable" else dict(passed=True, skipped=True))
    if "recovery_i" in ev:
        hand = "LR"[ev["strokes"][-1]["hand"]]
        approach["recovery"] = check_approach(m,q,ev["recovery_i"],enforce=False,hand=hand)
        approach["passed"] &= approach["recovery"]["passed"]
    relay = check_approach(m, q, ev["relay_i"], enforce=False) if "relay_i" in ev else None
    from .turns import stages as contacts
    path = contacts(ev)
    stages = [(name, after, hand) for (name, hand), after in zip(
        path, [k for k,_ in path[1:]] + (["return_i"] if path else []), strict=True)]
    from turn_box.recovery_audit import transport
    evidence = transport(a, ev)
    scenario = ev.get("suction_recovery")
    if scenario:
        profile = leak.sample(scenario["mode"], e.dynamics["seed"], s)
        if (profile != e.profile or scenario["profile"] != profile.snapshot()
                or scenario["target_yaw_deg"] != s.end_phi):
            raise ValueError("Recovery parameters differ from the sampled grasp")
    elif e.profile:
        raise ValueError("Missing suction recovery metadata")
    checks = {
        "home": abs(q[0, AJ] - scene.HOME).max() < 1e-6 and abs(q[-1, AJ] - scene.HOME).max() < 1e-5,
        "finite": all(np.isfinite(a[k]).all() for k in ("qpos", "qvel", "ctrl", "time")),
        "free_box": m.joint("carton_free").type[0] == mj.mjtJoint.mjJNT_FREE,
        "side_only": a["side_cos"].min() > 0.995
        and a["seal_side"].all()
        and a["edge_clearance"].min() > 0,
        "no_unexpected_contacts": not a["unexpected"] and not a["touch"].all(axis=1).any(),
        "held": evidence["held"] and (bool(scenario) or not e.breaks)
        and e.peak_powered_utilization <= 1.0,
        "released": evidence["released"],
        "handoff": not a["touch"][ev["return_start_i"] :].any()
        and all(
            a["touch"][ev[b] : ev[c], j].any() and not a["touch"][ev[b] : ev[c], 1 - j].any()
            for b, c, j in stages
        ),
        "deck": edge.min() > 0.002 and visible.min() > 0 and abs(bottom).max() < 0.0005,
        "stable": a["tilt"].max() < 0.15 and abs(q[-1, -7:] - q[-501, -7:]).max() < 1.0e-5,
        "turn": evidence["turn"] and (not scenario or evidence["pull"]) and (
            face == "-X" or abs(angle[-1] - angle[off]) > 60.0
        ),
        "centered": alignment.accepts(dy, error)
        and abs(q[lock, -7:] - q[-1, -7:]).max() < 0.0002,
        "joint_limits": margin > 0 and speed < 3.1416,
        "approach": approach["passed"] and (relay is None or relay["passed"]),
    }
    if 'feedback' in ev:
        from turn_box.feedback import validate
        checks["feedback"] = validate(ev, a["touch"])
    checks = {k: bool(v) for k, v in checks.items()}
    active = np.flatnonzero(n)
    return {
        "success": all(checks.values()),
        "task": "dual_arm_turn_and_center",
        "layout": "seam_band",
        "seed": seed,
        "scan": meta,
        "label": labels.info(i, face),
        "checks": checks,
        "initial_pose": q[0, -7:].tolist(),
        "final_pose": q[-1, -7:].tolist(),
        "transitions": poses,
        **dynamics.metadata(m),
        "duration_s": float(a["time"][-1]),
        "step_s": DT,
        "steps": len(q) - 1,
        "plan": asdict(s),
        "events": ev,
        "grip_face": "-X",
        "label_face": face,
        "turn_deg": float(angle[-1] - angle[0]),
        "powered_deg": float(angle[off] - angle[pull]),
        "passive_deg": float(angle[-1] - angle[off]),
        "end_face_angle_deg": float(error),
        "transfer_y_mm": float(1000 * (q[-1, -6] - q[0, -6])),
        "center_error_mm": float(1000 * dy),
        "min_transport_seals": int(n[pull - 160 : off].min()),
        "peak_powered_utilization": e.peak_powered_utilization,
        "first_seal_tick": int(active[0]) if active.size else None,
        "last_seal_tick": int(active[-1]) if active.size else None,
        "min_collision_margin_mm": float(1000 * edge.min()),
        "min_visual_margin_mm": float(1000 * visible.min()),
        "visual_margin_method": method,
        "max_abs_bottom_gap_mm": float(1000 * abs(bottom).max()),
        "max_tilt_deg": float(a["tilt"].max()),
        "max_joint_speed_rad_s": float(speed),
        "joint_margin_rad": float(margin),
        "approach": approach,
        "relay_approach": relay,
        "max_outward_mm": float(rebound),
        "correction_mm": float(1000 * controlled.sum()),
        "unexpected": [str(k) for k in a["unexpected"]],
        "seal_breaks": e.breaks,
        **({"suction_recovery": evidence} if scenario else {}),
    }


def run(task):
    i, out, seed = task
    import hashlib

    from .physics_run import integrate, save

    dest = out / f"{i:02d}"
    dest.mkdir(exist_ok=False, parents=True)
    s = sample(i, seed)
    from .turns import FACES
    face = FACES[i-1]
    m = model(i, s, dest / "scene.xml", face)
    cmd, valves, ev, poses = generate(m, i, s, face)
    a, e = integrate(m, assets.half(i), cmd, valves)
    report = audit(m, i, s, a, e, ev, poses, seed, face)
    print(
        i,
        report["success"],
        report["turn_deg"],
        report["min_transport_seals"],
        report["min_visual_margin_mm"],
        [k for k, v in report["checks"].items() if not v],
        flush=True,
    )
    del a["unexpected"]
    np.savez_compressed(dest / "trajectory.npz", **a)
    report["sha256"] = {
        name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
        for name in ("scene.xml", "trajectory.npz")
    }
    save(dest / "summary.json", report)
    return report


def mechanical_checks(m, a, ev):
    """Reuse the station wrist and peel criteria, adapting overhead to actual dimensions."""
    from constraints.core import Episode, Violation
    from constraints.turn_box import TurnBox

    episode = Episode(m, a, ev)
    rules = TurnBox()
    details = {}
    failures = []
    from turn_box.recovery_audit import release
    for test in (rules.wrists, release):
        try:
            details[test.__name__] = test(episode)
        except Violation as error:
            failures.append(str(error))
    q = a["qpos"]
    active = a["touch"] | a["sealed"].any(axis=2) | (a["hit"] > 0)
    rot = Rotation.from_quat(np.roll(q[:, -4:], -1, axis=1)).as_matrix()
    top = q[:, -5] + abs(rot[:, 2]) @ m.geom("carton_collision").size
    clearance = (a["tool_bottom"][:, ::-1] - top[:, None])[active]
    details["idle_clearance_mm"] = float(1000 * clearance.min()) if clearance.size else None
    if not clearance.size or clearance.min() < rules.parked_above_m:
        failures.append("Insufficient overhead clearance for idle arm")
    if (
        active.all(axis=1).any()
        or active[: ev["approach_i"]].any()
        or active[ev["peel_end_i"] : ev["push_i"]].any()
        or active[ev["return_start_i"] :].any()
    ):
        failures.append("Simultaneous contact or contact outside manipulation")
    return dict(passed=not failures, failures=failures, **details)


def replay(task, *, slot=None):
    """Re-integrate saved controls and compare every archived array."""
    import hashlib
    import json

    from .physics_run import integrate, save

    i, out, _ = task
    folder = out / f"{slot or i:02d}"
    summary = json.loads((folder / "summary.json").read_text())
    for filename in ["scene.xml", "trajectory.npz"]:
        if summary["sha256"][filename] != hashlib.sha256((folder / filename).read_bytes()).hexdigest():
            raise ValueError(f"Archive checksum mismatch for {folder / filename}")
    m = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    if dynamics.describe(m) != summary.get("dynamics"):
        raise ValueError("Replay packing mismatch")
    half = m.geom("carton_collision").size.copy()
    np.testing.assert_allclose(half, assets.half(i), atol=1e-9)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as saved:
        a, e = integrate(m, half, saved["ctrl"], saved["valves"])
        checks = audit(
            m,
            i,
            Pick(**summary["plan"]),
            a,
            e,
            summary["events"],
            summary["transitions"],
            summary["seed"],
            summary["label_face"],
        )
        mechanical = mechanical_checks(m, a, summary["events"])
        del a["unexpected"]
        if set(saved.files) != set(a):
            raise ValueError(f"Trajectory fields have changed in {folder}")
        fields = [k for k in saved.files if np.array_equal(a[k], saved[k])]
        result = {
            "index": i,
            "scan": summary["scan"]["id"],
            "samples": len(a["time"]),
            "success": len(fields) == len(a) and checks["success"] and mechanical["passed"],
            "mechanical": mechanical,
            "matching_fields": fields,
            "max_abs_qpos_error": float(abs(a["qpos"] - saved["qpos"]).max()),
        }
        if "suction_recovery" in checks:
            result["suction_recovery"] = checks["suction_recovery"]
            if result["suction_recovery"] != summary.get("suction_recovery"):
                raise ValueError("Recovery evidence mismatch")
        if "final_alignment" in summary["events"]:
            result["final_alignment"] = final_alignment(summary["events"]).snapshot()
        print(i, result["success"], len(fields), result["max_abs_qpos_error"], flush=True)
        save(folder / "replay.json", result)
        return result


def aggregate(folder):
    import json

    from .physics_run import save

    for name, source in (("batch.json", "summary.json"), ("replay.json", "replay.json")):
        files = [folder / f"{i:02d}" / source for i in range(1, 10)]
        if all(p.is_file() for p in files):
            episodes = [json.loads(p.read_text()) for p in files]
            report = {"passed": all(item["success"] for item in episodes), "episodes": episodes}
            if name == "batch.json":
                historical = all("layout" not in t and t["label_face"] == "+Y"
                                 for t in episodes)
                report["layout"] = "legacy" if historical else "seam_band"
            save(folder / name, report)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=D / "results/rgbd9-band")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--seed", type=int, default=2468)
    p.add_argument("--only", nargs="+", type=int, choices=range(1, 10), default=range(1, 10))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.jobs < 1 or args.seed < 0 or len(set(args.only)) != len(args.only):
        p.error("Specify a nonnegative seed, one or more jobs and unique carton numbers.")
    tasks = [(i, args.folder, args.seed) for i in args.only]
    if not args.verify and any((out / f"{i:02d}").exists() for i, out, _ in tasks):
        p.error("An episode folder exists. Use --verify or specify a new --folder.")
    with ProcessPoolExecutor(args.jobs) as pool:
        reports = list(pool.map(replay if args.verify else run, tasks))
    ok = all(item["success"] for item in reports)
    aggregate(args.folder)
    if not ok:
        raise SystemExit("Physics checks failed. See summary.json")
