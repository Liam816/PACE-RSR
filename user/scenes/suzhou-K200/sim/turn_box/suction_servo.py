"""Visual loss detection and same-pulse, contact-tested side regrasp."""

import numpy as np
from scipy.interpolate import CubicSpline

from build import TABLE, DT
from constraints.turn_box import deck_bounds
from motion import goal, smooth
from . import arms
from .feedback import PERIOD, contact, wrap
from .varied import at_wrist


def lost(view, half, offset):
    """Residual of the actual pad relative to the moving face (including its rotation)."""
    x, y, angle = view["pose"]
    a = np.radians(angle)
    dx, dy = np.subtract(view["pad"][:2], [x, y])
    gap = -(dx * np.cos(a) + dy * np.sin(a) + half[0])
    slide = -dx * np.sin(a) + dy * np.cos(a) - offset
    return gap > 0.012 or abs(slide) > 0.019 or abs(wrap(view["yaw_deg"] - angle)) > 7.0


def grip(pose, half, offset, z, gap, dip):
    x, y, a = pose
    c, t = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    radius = half[0] - 0.0009 + gap
    return goal(x - radius * c - offset * t, y - radius * t + offset * c, a, height=z, dip=dip)


class Pull:
    """Monitor transfer through the head tracker. No access to cup state or failure labels."""

    def __init__(self, servo, plan):
        self.servo, self.plan = servo, plan
        self.e, self.ev = servo.engine, servo.events
        self.half = self.e.half
        self.event = self.ev["suction_recovery"]
        self.original = self.e.cmd

    def observe(self):
        e = self.e
        pose = self.servo.tracker.observe(e.d.qpos)
        if pose is None:
            return None
        normal = e.d.xmat[e.m.body("suction_R").id]
        view = dict(
            tick=e.i,
            pose=pose.tolist(),
            pad=e.d.site("pad_R").xpos.tolist(),
            yaw_deg=float(np.degrees(np.arctan2(normal[3], normal[0]))),
            contact=contact(e, 1),
        )
        self.event["observations"].append(view)
        return view

    def advance(self, stop):
        e = self.e
        while e.i < stop:
            e.step((False, e.i >= self.ev["on_i"]))
            if self.servo.guard and e.i % 10 == 0:
                self.servo.guard(e, self.ev)

    def run(self, block):
        e = self.e
        e.cmd = np.vstack((e.cmd[: e.i], block))
        self.ev["off_i"] = len(e.cmd)
        while e.i < len(e.cmd):
            self.advance(min(e.i + PERIOD, len(e.cmd)))
            self.observe()

    def execute(self, path):
        desired = np.tile(arms.HOME, (round(path.knots[-1][0] / DT) + 1, 1))
        desired[:, 7:] = path.curve(arms.times(path.knots[-1][0]))
        self.run(arms.feed(self.e.m, desired)[1:])

    def monitor(self):
        e, ev = self.e, self.ev
        self.advance(ev["pull_i"])
        misses = 0
        while e.i + PERIOD < ev["handoff_i"]:
            self.advance(e.i + PERIOD)
            obs = self.observe()
            if obs is None:
                misses = 0
                continue
            misses = misses + 1 if lost(obs, self.half, self.plan.offset) else 0
            if misses >= 2:
                self.event["detected_i"] = e.i
                return obs
        raise ValueError("No sustained loss of box following")

    def brake(self, near):
        """Short reaction and smooth coast. Finish the turn slowly if already within reach."""
        e = self.e
        handoff, off = self.ev["handoff_i"], self.ev["off_i"]
        length = handoff - e.i if near else min(145, handoff - e.i)
        t = np.arange(2 * length + 1) / (2 * length)
        idx = length * (2 * t - t * t)
        curve = CubicSpline(np.arange(length + 1), self.original[e.i : e.i + length + 1])
        self.run(curve(idx))
        if near:
            delta = e.i - handoff
            for k in (
                "handoff_i",
                "peel_end_i",
                "ready_i",
                "reorient_i",
                "flip_back_end_i",
                "push_i",
            ):
                self.ev[k] += delta
            self.ev["off_i"] = off + delta
            e.cmd = np.vstack((e.cmd, self.original[handoff:]))
        else:
            self.run(np.tile(e.cmd[-1], (180, 1)))

    def probe(self, attempt):
        """Approach a fresh strip, press, then test a short normal draw."""
        s, e = self.plan, self.e
        face = self.servo.observe()
        z = TABLE + s.z - 0.012 * attempt
        offset = s.offset + 0.004 * attempt
        p = arms.Segment(e.m, q0=e.cmd[-1, 7:])
        center, rot = p.ik.pose(p.q0)
        a0 = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
        clear, _ = grip(face, self.half, offset, z, 0.078, s.dip)

        def roll(u):
            pos = (1 - u) * center + u * clear
            return goal(
                *pos[:2],
                a0 + u * wrap(face[2] - a0),
                height=pos[2] + 0.009 * np.sin(np.pi * u),
                dip=s.dip,
            )

        p.arc(0.93, roll, 46)
        self.execute(p)
        face = self.servo.observe()

        def target(gap):
            return grip(face, self.half, offset, z, gap, s.dip)

        p = arms.Segment(e.m, q0=e.cmd[-1, 7:])
        p.arc(0.86, lambda u: target(0.078 * (1 - u)), 48)
        p.arc(1.24, lambda u: target(-s.preload * u), 22)
        p.arc(1.54, lambda u: target(-s.preload), 8)
        self.execute(p)
        start = e.i
        before = self.servo.observe()
        p = arms.Segment(e.m, q0=e.cmd[-1, 7:])
        center, half = deck_bounds(e.m)
        a = np.radians(before[2])
        direction = -np.array([np.cos(a), np.sin(a)])
        # Keep the footprint on the deck, even when pulling a wide carton
        # diagonally. Shift the test draw toward the conveyor axis if necessary.
        margin = before[0] - (center[0] - half[0] + np.linalg.norm(self.half[:2]))
        dx = max(0.038 * direction[0], min(0.004, 0.012 - margin))
        dy = np.sqrt(0.038**2 - dx**2)
        base, frame = target(-s.preload)

        def test(u):
            return base + np.array([dx, dy, 0]) * u, frame

        p.arc(0.70, test, 36)
        p.arc(0.90, lambda u: test(1), 6)
        self.execute(p)
        after = self.servo.observe()
        draw = float((after[:2] - before[:2]) @ [dx, dy] / 0.038)
        ok = draw > 0.022 and abs(wrap(after[2] - before[2])) < 5.0
        self.event["probes"].append(
            dict(
                start_i=start,
                end_i=e.i,
                followed=bool(ok),
                draw_mm=1000 * draw,
                offset_m=offset,
                height_m=z,
            )
        )
        return ok, after, offset, z

    def resume(self, pose, offset, z):
        """Join the remaining calibrated wrist sweep from the observed new grasp."""
        from rgbd9.full import sweep, withdraw

        s, e = self.plan, self.e
        p = arms.Segment(e.m, q0=e.cmd[-1, 7:])
        base, r = p.ik.pose(p.q0)
        a0 = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
        u0 = np.clip((pose[1] - s.y) / (s.end_y - s.y), 0.1, 0.8)
        duration = round(s.duration * (1 - u0) + 0.85, 3)
        anchor = np.array(sweep(s, u0))
        # The observed carton need not be on the original reference after slip.
        q5 = p.q0[4]
        initial = grip([anchor[0], anchor[1], a0], self.half, offset, z, -s.preload, s.dip)[0]
        for f in np.linspace(0, 1, 155)[1:]:
            v = arms.joint_roll(f, 1.0, 0.21)
            u = u0 + (1 - u0) * v
            ref = np.array(sweep(s, u))
            ref[2] += (a0 - anchor[2]) * (1 - smooth(v / 0.65))
            point, frame = grip(ref, self.half, offset, z, -s.preload, s.dip)
            target = point + (base - initial) * (1 - smooth(v / 0.65)), frame
            at_wrist(p, f * duration, target, q5 - np.deg2rad(s.wrist) * (u - u0))
        off = duration + 0.16
        withdraw(p, s, target, off)
        end = p.knots[-1][0]
        t = arms.times(end + arms.FLIP_BACK)
        q = p.curve(t)
        q[t >= end] = arms.READY
        q[:, 4] += np.pi * arms.joint_roll(t - end - 0.22, arms.FLIP_BACK - 0.52)
        desired = np.tile(arms.HOME, (len(t), 1))
        desired[:, 7:] = q
        e.cmd = np.vstack((e.cmd[: e.i], arms.feed(e.m, desired)))
        self.ev.update(
            handoff_i=e.i + round(duration / DT),
            off_i=e.i + round(off / DT),
            peel_end_i=e.i + round((off + arms.PEEL) / DT),
            ready_i=e.i + round(end / DT),
            reorient_i=e.i + round((end + 0.22) / DT),
            flip_back_end_i=len(e.cmd) - 301,
            push_i=len(e.cmd),
        )

    def control(self):
        obs = self.monitor()
        # Choose from visible pose and remaining reach, never the sampled mode.
        near = obs["pose"][2] > -26 and obs["pose"][1] > 0.205
        self.brake(near)
        if not near:
            for attempt in (1, 2):
                ok, pose, offset, z = self.probe(attempt)
                if ok:
                    self.resume(pose, offset, z)
                    break
            else:
                raise ValueError("No box following after two test draws")
        return self.e.cmd
