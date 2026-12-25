"""Stratified full task rollouts for the original 7b9120db66 carton.

Run from sim/ with K200_CUP_DEFORMATION=1 and python -m tenpack.original.
Accepted captures occupy 01..20 in work/ten-original, corresponding to
the tenth position in each ten-carton round. Invalid starts and failed
trials stay in attempts/. The tenpack entry point exports the full batch.
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import HALF, SEAM, D
from turn_box import dynamics, collect_varied, parcel, setups, vision
from turn_box.batch import save
from turn_box.task import Start

from . import original_pick

replay = collect_varied.replay
OUTPUT = D / "work/ten-original"
ID = "7b9120db66"
SLOTS = (
    (0, False, False),
    (1, True, False),
    (0, True, True),
    (2, True, False),
    (3, False, False),
    (2, False, True),
    (4, False, False),
)
# Straight and clockwise reach windows use one of two side-push routes.
ARC_LABELS = ("-X", "+Y", "+X", "-Y", "-X", "-Y", "+X", "+Y", "-X", "+Y", "+X", "-Y", "-Y")
COUNT = len(SLOTS) + len(ARC_LABELS)


def draw_setup(slot):
    if not 1 <= slot <= COUNT:
        raise ValueError(slot)
    if slot > len(SLOTS):
        index = slot - len(SLOTS) - 1
        label = ARC_LABELS[index]
        flip = int(label[0] == "-")
        return setups.Setup("+X" if flip else "-X", label, flip, index + 5, False)
    variant, flip, roller = SLOTS[slot - 1]
    cfg = setups.assignment(variant * 2)
    if bool(cfg.flip) != flip:
        cfg = setups.assignment(variant * 2, invert=True)
    return setups.Setup(cfg.grip, cfg.label, cfg.flip, variant, roller)


def infeed(pose, flip):
    """Compute both endpoints of the robot-side short face in the conveyor frame.

    A half-turn exposes the opposite local panel without altering the geometric
    orientation of the rectangular footprint.
    """
    heading = Rotation.from_quat(np.roll(pose[-4:], -1)).as_euler("ZYX", degrees=True)[0]
    tilt = float((heading + 90 - flip * 180 + 180) % 360 - 180)
    phi = np.radians(tilt - 90)
    mid = pose[1] - HALF[0] * np.sin(phi) - SEAM
    radius = abs(HALF[1] * np.cos(phi))
    orient = "straight" if abs(tilt) <= 3 else ("clockwise" if tilt < 0 else "counterclockwise")
    return {
        "tilt_deg": tilt,
        "front_center_mm": float(1000 * mid),
        "front_endpoints_mm": [float(1000 * (mid - radius)), float(1000 * (mid + radius))],
        "orientation": orient,
    }


def valid(info):
    return abs(info["tilt_deg"]) <= 30.0 and max(map(abs, info["front_endpoints_mm"])) <= 300.0


def presentation(folder, row):
    m = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    d = mj.MjData(m)
    target = parcel.label(row["label_face"])
    with np.load(folder / "trajectory.npz", allow_pickle=False) as a:
        q = a["qpos"]
        front = infeed(q[0, -7:], row["setup"]["flip"])
        d.qpos[:] = q[row["events"]["square_i"]]
    mj.mj_forward(m, d)
    before = {
        "visible": float(vision.visibility(m, d, target)),
        "facing_deg": float(vision.facing(d, target)),
    }
    okay = valid(front) and before["visible"] >= 0.70 and abs(before["facing_deg"]) < 45.0
    return {"passed": bool(okay), "infeed": front, "before_square": before}


def check_slot(folder, row):
    """Verify label geometry, actual pickup, full path and handover before export."""
    from turn_box import kvdb_dataset
    from turn_box.setup_audit import series

    folder = Path(folder)
    dynamics.verify(folder, row)
    report = json.loads((folder / "placement.json").read_text())
    if not report["passed"] or not valid(report["infeed"]):
        raise ValueError(f"Invalid entry or label in {folder}")
    initial = Start(**row["start"])
    expected = infeed(initial.pose, initial.flip)
    if not valid(expected) or initial.flip != row["setup"]["flip"]:
        raise ValueError(f"Invalid initial pose in {folder}")
    for key in ("front_center_mm", "front_endpoints_mm", "tilt_deg"):
        np.testing.assert_allclose(report["infeed"][key], expected[key], rtol=0, atol=1e-6)
    if row["setup"]["variant"] < 5:
        return kvdb_dataset.check_slot(folder, row)
    checks = row["checks"]
    if (
        row["transport_mode"] != "sealed_arc"
        or not row["success"]
        or row["failures"]
        or row["breaks"]
        or row["table"]["outside_steps"]
        or checks["loaded"]["min_seals"] < 12
        or checks["contacts"]["simultaneous_steps"]
        or checks["carton"]["max_uncontrolled_mm"] > 0.05
        or checks["optical"]["observed_grip"] != row["grip_face"]
        or "square_i" not in checks["approach"]
        or not all(a["passed"] for a in checks["approach"].values())
    ):
        raise ValueError(f"Failed trajectory constraints in {folder}")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as a:
        data = {key: a[key] for key in ("qpos", "valves", "sealed", "touch")}
    rules = original_pick.SealedSweep(setup=setups.Setup(**row["setup"]))
    metrics = rules.travel(data, row["events"])
    for key, value in metrics.items():
        np.testing.assert_allclose(value, checks["carton"][key], atol=1.0e-8, rtol=0)
    return series(folder)


def _attempt(stage, seed, cfg):
    """Resume a saved attempt or preserve an interrupted one before rerunning."""
    summary = stage / "summary.json"
    if summary.is_file():
        row = json.loads(summary.read_text())
        if row["seed"] != seed or row["setup"] != asdict(cfg):
            raise ValueError(f"Wrong attempt in {stage}")
        if not row["success"]:
            return row
        if (stage / "trajectory.npz").is_file():
            # A crash between asset relocation and publication can leave XML
            # with paths relative to the destination one directory higher.
            tree = ET.parse(stage / "scene.xml")
            tree.find("compiler").set("assetdir", os.path.relpath(D, stage) + "/")
            tree.write(stage / "scene.xml", encoding="unicode")
            return row
    if stage.exists():
        count = 1
        while stage.with_name(f"{stage.name}-partial-{count}").exists():
            count += 1
        stage.rename(stage.with_name(f"{stage.name}-partial-{count}"))
    if cfg.variant >= 5:
        return original_pick.trial(stage, seed, cfg)
    return collect_varied.trial((stage, seed, None, "diverse", cfg), physics_seed=dynamics.seed(seed, 10))


def collect(task):
    root, slot, first, limit = task
    root = Path(root).resolve()
    (root / "attempts").mkdir(parents=True, exist_ok=True)
    if limit <= 0 or first < 0:
        raise ValueError("Expected a positive attempt limit and nonnegative seed")
    destination = root / f"{slot:02d}"
    cfg = draw_setup(slot)
    if destination.exists():
        saved = json.loads((destination / "summary.json").read_text())
        if saved["setup"] != asdict(cfg) or saved["seed"] - first - slot + 1 not in range(
            0, limit * COUNT, COUNT
        ):
            raise ValueError(f"{destination} already holds another collection")
        check_slot(destination, saved)
        return saved
    trials = []
    for attempt in range(limit):
        seed = first + slot - 1 + attempt * COUNT
        stage = root / "attempts" / f"{slot:02d}-{seed}"
        arc = cfg.variant >= 5
        candidate = (original_pick.draw if arc else setups.draw)(seed, cfg)[0]
        front = infeed(candidate.pose, cfg.flip)
        status = {"seed": seed, "setup": asdict(cfg), "start": asdict(candidate), "infeed": front}
        trials.append(status)
        if not valid(front):
            status["failure"] = "out of band"
            save(root / "attempts" / f"{slot:02d}.json", trials)
            continue
        row = _attempt(stage, seed, cfg)
        status["dynamics"] = row.get("dynamics")
        status["failures"] = row["failures"]
        if row["success"]:
            gate = presentation(stage, row)
            save(stage / "placement.json", gate)
            status["presentation"] = gate
            if gate["passed"]:
                check_slot(stage, row)
                tree = ET.parse(stage / "scene.xml")
                tree.find("compiler").set("assetdir", os.path.relpath(D, destination) + "/")
                tree.write(stage / "scene.xml", encoding="unicode")
                stage.rename(destination)
                save(root / "attempts" / f"{slot:02d}.json", trials)
                print("SUCCESS", slot, seed, front, gate, flush=True)
                return row
        save(root / "attempts" / f"{slot:02d}.json", trials)
        print("retry", slot, status, flush=True)
    print("Exhausted", slot, flush=True)
    return None


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUTPUT)
    cli.add_argument("--first", type=int, default=2026122500)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--attempts", type=int, default=8)
    cli.add_argument("--slots", type=int, nargs="+", default=range(1, COUNT + 1))
    args = cli.parse_args()
    if args.jobs <= 0 or args.attempts <= 0 or args.first < 0:
        cli.error("Use a positive worker and trial count and a nonnegative seed")
    if len(set(args.slots)) != len(args.slots) or not all(1 <= k <= COUNT for k in args.slots):
        cli.error(f"Select distinct slots from 1 through {COUNT}")
    (args.root / "attempts").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(
            pool.map(collect, [(args.root, slot, args.first, args.attempts) for slot in args.slots])
        )
    print("Accepted", sum(row is not None for row in rows), "/", len(rows), flush=True)
    if not all(rows):
        raise SystemExit("Missing slots " + str([i for i, row in zip(args.slots, rows) if not row]))
