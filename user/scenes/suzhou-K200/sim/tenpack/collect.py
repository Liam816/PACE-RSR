"""Collect distinct, contact-validated scan episodes on the ten-carton schedule."""

import argparse
import json
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from photo.engine import sha
from preferences import final_alignment
from . import quota
from turn_box import dynamics
from rgbd9 import assets, full, infeed, sequence, turns
from rgbd9.physics_run import integrate, save

ROOT = assets.SIM / "results/k200-200"
SEED = 25122026


def recovery_pick(i, slot, attempt, seed, mode):
    """Near panel allows a handoff to unpowered squaring after a short turn."""
    p = full.base_pick(i) if i in (1,5,7,8) and attempt%3==1 else full.sample(i)
    if i == 5 and mode == 'partial':
        # The narrow fifth scan otherwise comes to rest beyond the passive
        # wrist's reach. Shift the mid-turn arc inward before the handoff.
        p = replace(full.base_pick(i),mid=1.361,end_x=1.301,bump=-.022,bump_at=.793,delay=.10)
    r = np.random.default_rng([seed,slot,attempt,74])
    scale = max(.075,.68**(attempt//3))
    x,y,a,offset,t = r.uniform(-scale,scale,5)
    return replace(p, x=p.x+.006*x, y=p.y+.060*y, phi=p.phi+3*a,
                   offset=p.offset+.001*offset, duration=round(p.duration+.15*t,3),
                   flip=r.uniform(168.3,171.7)), "-X"


def proposal(i, slot, attempt, seed):
    if slot in (182, 184, 185, 186, 187, 189):
        return cross_seam(i, slot, attempt, seed)
    if (slot == 16 and attempt >= 4) or (22 <= slot <= 39 and (slot != 22 or attempt >= 3)):
        return spread(i, slot, attempt, seed)
    # A different label changes the unpowered handover and removes the
    # tight 90-degree sweep of the two wide early entries.
    switch_at = (10 if i == 2 else 15) if slot < 10 else 8
    if i in (2, 4) and slot <= 14 and attempt >= switch_at:
        p = full.sample(i)
        r = np.random.default_rng([seed, slot, attempt, 5])
        scale = max(0.05, 0.75 ** ((attempt - 8) // 2))
        x, y, a, t, w, o = r.uniform(-scale, scale, 6)
        return replace(
            p,
            x=p.x + 0.005 * x,
            y=p.y + 0.074 * y,
            phi=p.phi + 2.7 * a,
            duration=round(p.duration + 0.12 * t, 3),
            wrist=p.wrist + w * 1.4,
            offset=p.offset + 0.001 * o,
            flip=r.uniform(168.25, 171.75),
        ), "-X"
    if slot > 40 or attempt >= 24:
        return varied(i, slot, attempt, seed)
    # First four placements per model probe the original pickup window.
    r = np.random.default_rng([seed, slot, attempt])
    p = full.sample(i)
    dx, dy, da, dt, do = {
        2: (5, 56, 2.5, 0.15, 2),
        6: (3, 43, 1.6, 0.10, 1),
        9: (4, 46, 1.5, 0.12, 1.2),
    }.get(i, (14, 113, 6.5, 0.28, 3))
    scale = (1.0, 0.72, 0.43, 0.24, 0.11, 0.045)[min(5, attempt // 3)]
    x, y, a, t, o, w, f = r.uniform(-scale, scale, 7)
    p = replace(
        p,
        x=p.x + 0.001 * dx * x,
        y=p.y + 0.001 * dy * y,
        phi=p.phi + da * a,
        duration=round(p.duration + t * dt, 3),
        offset=p.offset + 0.001 * do * o,
        wrist=p.wrist + w * 2.0,
        flip=p.flip + f * 1.1,
    )
    return p, turns.FACES[i - 1]


def cross_seam(i, slot, attempt, seed):
    """Include the less accessible infeed side for asymmetric grip windows."""
    from .straights import choices, entry

    if i in (2, 6):
        p, _ = choices(i)[1]
    elif i == 4:
        p = entry(i, 1.328, -0.120, -4.5, offset=-0.078, z=0.158, mid=1.391)
    elif i == 5:
        p = entry(i, 1.290, -0.110, -5.0, offset=-0.040, z=0.155)
    elif i == 7:
        p = entry(i, 1.292, -0.105, 0.0, offset=-0.044, z=0.150)
    else:
        p = entry(i, 1.290, -0.140, 0.0)
    r = np.random.default_rng([seed, slot, attempt, 19])
    scale = max(0.009, 0.63 ** (attempt // 2))
    x, y, a, t, w, o = r.uniform(-scale, scale, 6)
    return replace(
        p,
        x=p.x + 0.005 * x,
        y=p.y + 0.058 * y,
        phi=p.phi + 1.25 * a,
        wrist=p.wrist + 1.45 * w,
        duration=round(p.duration + 0.12 * t, 3),
        offset=p.offset + 0.001 * o,
        flip=r.uniform(168.3, 171.7),
    ), "-X"


def spread(i, slot, attempt, seed):
    from .straights import choices

    r = np.random.default_rng([seed, slot, attempt, 29])
    p = full.sample(i)
    face = turns.FACES[i - 1]
    if i in (2, 6, 9):
        if slot >= 20 and attempt < 18:
            p, face = choices(i)[int(slot > 30)]
        else:
            face = "-X"
    if i == 4:
        face = "-X"
    # Near-contact continuity is more restrictive for wide boxes.
    tight = i in (2, 4, 6, 9)
    width = (0.006, 0.068, 2.3, 0.11, 0.0012) if tight else (0.013, 0.125, 5.9, 0.25, 0.0026)
    scale = max(0.012, 0.67 ** (attempt // 2))
    x, y, a, t, o = width * r.uniform(-scale, scale, 5)
    return replace(
        p,
        x=p.x + x,
        y=p.y + y,
        phi=p.phi + a,
        duration=round(p.duration + t, 3),
        offset=p.offset + o,
        wrist=p.wrist + r.uniform(-1.8, 1.8) * scale,
        flip=r.uniform(168.2, 171.8),
    ), face


def varied(i, slot, attempt, seed):
    """Stratify route choice separately from continuous approach and grasp noise."""
    from .alternate import choices

    r = np.random.default_rng([seed, slot, attempt, 1])
    standard = (full.sample(i), turns.FACES[i - 1])
    options = [standard, *choices(i)]
    k = (slot - 1) // 10
    if k in range(4, 10) and i in (1, 3, 4, 5, 7, 8):
        options = [standard, (full.base_pick(i), "+Y"), (full.sample(i), "-X")]
        if i in (3, 5, 8):
            options[2] = (full.base_pick(i), "-X")
    if k in range(4, 10) and i in (2, 6, 9):
        options = [standard, (full.sample(i), "-X"), (full.base_pick(i), "-X")]
    pick = (k - 3) % len(options)
    if k >= 10:
        return mixed(i, k, attempt, seed, r, options)
    if attempt >= 24:
        pick = (attempt // 4) % len(options)
    p, face = options[pick]
    # Keep the first part of each batch on the wider pickup windows even
    # when a later grasp stratum is available.
    if i == 9 and face == "+Y" and attempt < 10:
        p = replace(p, end_y=p.end_y - 0.004)
    dx, dy, da, dt, do = {
        2: (6, 78, 3.0, 0.12, 1.6),
        6: (6, 68, 2.8, 0.13, 1.6),
        9: (6, 66, 2.7, 0.12, 1.5),
        4: (9, 80, 3.7, 0.18, 2.2),
        8: (8, 79, 3.6, 0.21, 2),
    }.get(i, (12, 109, 5.7, 0.26, 3))
    scale = (1.0, 0.74, 0.52, 0.34, 0.2, 0.11, 0.055, 0.03)[min(7, attempt // 3)]
    if attempt >= 24:
        scale = 0.08 if attempt < 36 else 0.012
    x, y, a, t, o, w, f = r.uniform(-scale, scale, 7)
    # Large diagonal spans make the rail limit particularly tight. Change
    # the grasp location less than the unconstrained conveyor-axis offset.
    if i in (2, 6, 9) and attempt < 12:
        x *= 0.7
        o *= 0.4
        t *= 0.7
        w *= 0.7
    flip = p.flip + f * 0.95
    if i in (2, 6, 9) and 4 <= k <= 9:
        flip = 170.0 + f * 1.7
    return replace(
        p,
        x=p.x + dx * x * 0.001,
        y=p.y + dy * y * 0.001,
        phi=p.phi + da * a,
        offset=p.offset + do * o * 0.001,
        duration=round(p.duration + t * dt, 3),
        wrist=p.wrist + w * 1.85,
        flip=flip,
    ), face


def mixed(i, k, attempt, seed, r, options):
    """Randomize the order of ten additional placement strata per model."""
    from . import straights

    extras = straights.choices(i)
    home, face = options[0]
    wide = i in (2, 6, 9)
    if not wide:
        # Reach the other side of the seam with the pad closer to the arm.
        tilt = 0.0 if i in (1, 7, 8) else -6.0
        target = -0.095 if i in (4, 5, 7) else 0.115
        x = 1.292 if tilt == 0.0 else 1.276
        y = home.y + (
            target - infeed.describe(i, home.x, home.y, home.phi)["front_center_mm"] / 1000.0
        )
        extras = [(replace(home, x=x, y=y, phi=tilt - 90.0, offset=-0.044), "-X")]
    # Each member uses its own seed stream, including retries. For the
    # widest cartons the straight/clockwise entries avoid the rail sweep.
    alternate = options[1]
    near = (home, "-X")
    routes = [
        extras[0],
        extras[-1],
        extras[0],
        extras[-1],
        near,
        options[0],
        alternate,
        near,
        options[0],
        alternate,
    ]
    order = quota.mixed_order(seed, i)
    index = int(order[k - 10])
    p, face = routes[index]
    if attempt >= 12 and not wide and index < 4:
        # Use the proven grasp arc if the opposite-angle approach is unreachable.
        p, face = near
    if attempt >= 24:
        p, face = near
    scale = (1.0, 0.74, 0.52, 0.33, 0.21, 0.13, 0.08, 0.04, 0.022)[min(attempt // 3, 8)]
    if attempt == 12 and not wide and index < 4:
        scale = 0.8
    if attempt >= 33:
        scale = 0.006
    x, y, a, t, w, o = r.uniform(-scale, scale, 6)
    dx, dy, da, dt, do = (
        (0.005, 0.087, 2.3, 0.12, 0.0013) if wide else (0.012, 0.125, 5.2, 0.24, 0.0025)
    )
    if attempt < 9:
        # Spread across the conveyor even when a narrow X range constrains
        # IK. Gradually return to the feasible window on a failed attempt.
        bias = (0.085 if index % 2 == 0 else -0.085) * scale
    else:
        bias = 0.0
    if i == 9 and face == "+Y" and attempt < 8:
        p = replace(p, end_y=p.end_y - 0.004)
    return replace(
        p,
        x=p.x + dx * x,
        y=p.y + dy * y + bias,
        phi=p.phi + da * a,
        offset=p.offset + do * o,
        duration=round(p.duration + dt * t, 3),
        wrist=p.wrist + 1.8 * w,
        flip=r.uniform(168.2, 171.8),
    ), face


def make_guard(model):
    """Reject obviously invalid candidates early. Final checks still use every tick."""
    from constraints.turn_box import deck_bounds

    center, half = deck_bounds(model)

    def guard(engine, events):
        d = engine.d
        recovery = events.get("suction_recovery")
        if not recovery and (engine.breaks or (
            events["pull_i"] - 160 < engine.i <= events["off_i"] and engine.sealed[1].sum() < 12
        )):
            raise ValueError(f"Lost suction at {engine.i}")
        extent = abs(d.xmat[engine.box].reshape(3, 3)[:2]) @ engine.half
        if np.any(half - abs(d.xpos[engine.box, :2] - center) - extent <= 0.002):
            raise ValueError(f"Deck margin at {engine.i}")
        if d.ncon > 4:
            for g, h in d.contact.geom:
                if g == engine.cart:
                    g, h = h, g
                if h != engine.cart or not (g == engine.deck or g in engine.cups):
                    raise ValueError(f"Contact {engine.names[g]}, {engine.names[h]} at {engine.i}")

    return guard


def archive(path, arrays):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, values in arrays.items():
            with z.open(name + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(values), allow_pickle=False)


def physics_key(i, seed, slot, attempt, mode):
    key = dynamics.seed(seed, slot, attempt)
    if not mode:
        return key
    # Two independent packings of the same SKU. Prefer the heavier draw
    # without making any mass a deterministic indicator of lost suction.
    choices = [key, dynamics.seed(key, 1)]
    return max(choices, key=lambda k: dynamics.sample(assets.half(i), k)["mass_kg"])


def run(folder, i, s, face, log, *, feedback=True):
    info = infeed.describe(i, s.x, s.y, s.phi)
    log.update(info)
    if not 167.99 <= s.flip <= 172.01:
        return ["J5 angle outside range"]
    if max(map(abs, info["front_endpoints_mm"])) > 300 or abs(info["tilt_deg"]) > 30:
        return ["band"]
    mode = log.get("recovery_mode")
    key = physics_key(i, log["seed"], log["slot"], log["attempt"], mode)
    log["physics_seed"] = key
    m = full.model(i, s, folder / "scene.xml", face, physics_seed=key, recovery_mode=mode)
    log.update(dynamics.metadata(m))
    journal = {}
    try:
        cmd, valves, ev, poses = full.generate(m, i, s, face, guard=make_guard(m),
                                              feedback=feedback, journal=journal)
    except (ValueError, RuntimeError, AssertionError, IndexError):
        if journal and feedback:
            stopped = journal['engine']
            save(folder / "stopped.json", dict(success=False,tick=stopped.i,
                                               events=journal['events']))
            valves = np.zeros((stopped.i,2),bool)
            events = journal['events']
            valves[events['on_i']:events['off_i'],1] = True
            archive(folder / "partial.npz",dict(ctrl=stopped.cmd[:stopped.i],valves=valves,
                    last_qpos=stopped.d.qpos, last_qvel=stopped.d.qvel))
        raise
    finally:
        if journal:
            event = journal["events"].get("suction_recovery", {})
            log["observed_loss"] = "detected_i" in event
    if ev.get("feedback"):
        save(folder / "feedback.json", ev["feedback"])
    a, e = integrate(m, assets.half(i), cmd, valves)
    row = full.audit(m, i, s, a, e, ev, poses, log["seed"], face)
    mech = full.mechanical_checks(m, a, ev)
    log.update(
        margin=row["min_collision_margin_mm"],
        center=row["center_error_mm"],
        yaw=row["end_face_angle_deg"],
        unexpected=row["unexpected"],
    )
    if not row["success"] or not mech["passed"]:
        save(folder / "rejected.json", dict(row,success=False,mechanical=mech))
        del a["unexpected"]
        archive(folder / "trajectory.npz", a)
        return [k for k, v in row["checks"].items() if not v] + mech["failures"]
    del a["unexpected"]
    archive(folder / "trajectory.npz", a)
    del a, e, m, cmd, valves
    row["sha256"] = {name: sha(folder / name) for name in ("scene.xml", "trajectory.npz")}
    row.update(slot=log["slot"], attempt=log["attempt"], infeed=info, mechanical=mech)
    save(folder / "summary.json", row)
    metrics, _ = sequence.audit(i, folder)
    if not metrics["passed"]:
        return [k for k, v in metrics["checks"].items() if not v]
    save(folder / "sequence.json", metrics)
    # Check that the prescribed label remains readable at the accepted pose.
    from rgbd9 import labels

    visual, _ = labels.verify(i, folder=folder)
    log["optical"] = visual["final"]
    if not visual["passed"]:
        return ["head label"]
    return []


def reject(folder, failures):
    """A failed sequence or optical audit invalidates the provisional summary."""
    summary = folder / "summary.json"
    if summary.exists():
        row = json.loads(summary.read_text())
        save(summary, dict(row, success=False, failures=failures))
        summary.replace(folder / "rejected.json")


def collect(task):
    root, slot, seed, trials = task
    i = (slot - 1) % 10 + 1
    mode = quota.mode(slot, seed)
    dest = root / f"{slot:02d}"
    path = root / "attempts" / f"{slot:02d}.jsonl"
    if (dest / "summary.json").is_file():
        saved = json.loads((dest / "summary.json").read_text())
        if (saved["seed"] != seed or saved["events"].get("final_alignment") != final_alignment().snapshot()
                or saved["events"].get("suction_recovery", {}).get("mode") != mode):
            raise ValueError(f"Wrong batch seed, recovery mode or final alignment settings in {dest}")
        return True
    first = 0
    if path.exists():
        last = json.loads(path.read_text().splitlines()[-1])
        if last["seed"] != seed or last.get("recovery_mode") != mode:
            raise ValueError(f"Wrong attempt seed or recovery mode in {path}")
        first = last["attempt"] + bool(last["failures"])
    for attempt in range(first, first + trials):
        s, face = (recovery_pick(i,slot,attempt,seed,mode) if mode else
                   proposal(i, slot, attempt, seed))
        start = monotonic()
        log = {
            "recovery_mode": mode,
            "observed_loss": False,
            "slot": slot,
            "scan": i,
            "attempt": attempt,
            "seed": seed,
            "plan": asdict(s),
            "label_face": face,
        }
        with TemporaryDirectory(prefix=f".{slot:02d}-", dir=root) as tmp:
            try:
                failures = run(Path(tmp), i, s, face, log)
            except (ValueError, RuntimeError, AssertionError, IndexError) as exc:
                failures = [f"{type(exc).__name__}: {str(exc)[:500]}"]
                log["trace"] = traceback.format_exc(limit=5)
            log.update(seconds=round(monotonic() - start, 2), failures=failures)
            with path.open("a") as f:
                f.write(json.dumps(log, ensure_ascii=False) + "\n")
            print(
                slot, attempt, log["seconds"], str(failures)[:140] if failures else "OK", flush=True
            )
            if failures and ((Path(tmp)/"partial.npz").exists() or
                             (Path(tmp)/"trajectory.npz").exists()):
                reject(Path(tmp), failures)
                save(Path(tmp)/"status.json",dict(log, success=False))
                # Keep the depth of the compiled MJCF assetdir unchanged.
                Path(tmp).rename(root / f"rejected-{slot:02d}-{attempt}")
            if not failures:
                Path(tmp).rename(dest)
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trials", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=20)
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "attempts").mkdir(parents=True, exist_ok=True)
    slots = args.only or [
        k * 10 + i for k in range(args.first - 1, args.last) for i in range(1, 10)
    ]
    assert len(set(slots)) == len(slots) and all(1 <= k <= 200 and k % 10 for k in slots)
    with ProcessPoolExecutor(args.workers) as pool:
        status = list(pool.map(collect, [(root, k, args.seed, args.trials) for k in slots]))
    if not all(status):
        raise SystemExit(f"Unfilled: {[k for k, v in zip(slots, status) if not v]}")


if __name__ == "__main__":
    main()
