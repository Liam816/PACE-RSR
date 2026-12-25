"""Recompute K200 start, separation and motion metrics from physical states."""

import csv
import hashlib
import json
from collections import Counter

import numpy as np

from build import AJ
from photo.engine import sha
from preferences import final_alignment, LEGACY_ALIGNMENT
from turn_box import dynamics
from rgbd9 import assets, full, infeed, labels, sequence
from rgbd9.mosaic import BOXES
from turn_box import parcel, scene
from turn_box.batch import save

from . import original, quota

CARTONS = (*BOXES, (original.ID, "K200 原场景箱"))
SLOTS = range(1, 201)


def load(path):
    return json.loads(path.read_text())


def verify(folder, force=False):
    slot = int(folder.name)
    i = slot % 10
    row = load(folder / "summary.json")
    dynamics.verify(folder, row)
    if not row["success"]:
        raise ValueError(f"Unaccepted {folder}")
    check = folder / "replay.json"
    if i:
        if row["slot"] != slot or row["scan"]["id"] != assets.IDS[i - 1]:
            raise ValueError(f"Wrong carton in {folder}")
        if force or not check.exists():
            full.replay((i, folder.parent, None), slot=slot)
        replay = load(check)
        limits = row["events"].get("final_alignment")
        if (not replay["success"] or replay["max_abs_qpos_error"] > 1.0e-9
                or replay.get("final_alignment") != limits):
            raise ValueError(f"Failed physics replay {folder}")
        seq = load(folder / "sequence.json")
        if (not seq["passed"] or seq["trajectory_sha256"] != sha(folder / "trajectory.npz")
                or seq.get("final_alignment") != limits):
            raise ValueError(f"Invalid sequence for {folder}")
        if "suction_recovery" in row["events"]:
            evidence = row.get("suction_recovery")
            if (not evidence or replay.get("suction_recovery") != evidence
                    or seq.get("suction_recovery") != evidence):
                raise ValueError(f"Mismatched suction recovery evidence for {folder}")
        optical = folder / "label.json"
        if force or not optical.is_file():
            labels.verify(i, folder=folder)
        observed = load(optical)
        if not labels.verified(observed, row):
            raise ValueError(f"Invalid head label for {folder}")
    else:
        if force or not check.exists():
            original.replay(folder)
        original.check_slot(folder, row)
        replay = load(check)
        if (
            replay["max_qpos_error"] > 1.0e-9
            or replay.get("final_alignment") != row["events"].get("final_alignment")
            or not original.presentation(folder, row)["passed"]
        ):
            raise ValueError(f"Failed reference replay {folder}")
    return row


def metrics(folder, row):
    slot = int(folder.name)
    i = slot % 10
    ev = row["events"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        q = data["qpos"]
        ctrl = data["ctrl"]
        pads = data["pads"]
        if i and "suction_recovery" in ev:
            from turn_box.recovery_audit import transport

            evidence = transport(data, ev)
            if (row.get("suction_recovery") != evidence
                    or not all(evidence[k] for k in ("held", "released", "pull", "turn"))):
                raise ValueError(f"Unverified suction recovery for {folder}")
            min_seals = evidence["min_seals"]
        else:
            seals = data["sealed"][ev["pull_i"] - 160 : ev["off_i"], 1].sum(axis=1)
            min_seals = int(seals.min())
            if min_seals < 12 or row.get("seal_breaks", row.get("breaks")):
                raise ValueError(f"Unstable grip for {folder}")
        start = sequence.metric_pose(q[0])
        end = sequence.metric_pose(q[-1])
        feed = infeed.describe(i, *start) if i else original.infeed(q[0, -7:], row["setup"]["flip"])
        movements = np.stack(
            [
                pads[ev["pull_i"] : ev["off_i"], 1][
                    np.linspace(0, ev["off_i"] - ev["pull_i"] - 1, 101).astype(int)
                ],
                pads[ev["square_i"] : ev["return_start_i"], 1][
                    np.linspace(0, ev["return_start_i"] - ev["square_i"] - 1, 101).astype(int)
                ],
            ]
        )
        margin = row["min_collision_margin_mm"] if i else row["table"]["minimum_margin_mm"]
        dy, error = (labels.alignment_errors(i, *end, row["label_face"]) if i
                     else parcel.alignment_error(q[-1], row["label_face"]))
        limits = final_alignment(ev) if "final_alignment" in ev else LEGACY_ALIGNMENT
        if not limits.accepts(dy, error):
            raise ValueError(f"Carton outside centering tolerance in {folder}")
        if (
            not original.valid(feed)
            or not np.isfinite(q).all()
            or not np.isfinite(ctrl).all()
            or abs(q[[0, -1]][:, AJ] - scene.HOME).max() > 1e-5
            or not 0
            < ev["on_i"]
            < ev["pull_i"]
            < ev["off_i"]
            < ev["push_i"]
            < ev["square_i"]
            < ev["return_start_i"]
            < ev["return_i"]
            < len(q)
            or row["peak_powered_utilization"] > 1.0
            or margin < 2.0
            or row["unexpected"]
        ):
            raise ValueError(f"Physical checks failed for {folder}")
        return dict(
            slot=slot,
            index=i or 10,
            id=CARTONS[i - 1][0],
            name=CARTONS[i - 1][1],
            label_face=row["label_face"],
            grip_face=row["grip_face"],
            seed=row["seed"],
            mass_kg=row["mass_kg"],
            physics_seed=row.get("dynamics", {}).get("seed"),
            recovery_mode=(ev.get("suction_recovery") or {}).get("mode"),
            com_m=row.get("dynamics", {}).get("com_m"),
            attempt=row.get("attempt"),
            **feed,
            start_xy_yaw=start.tolist(),
            end_xy_yaw=end.tolist(),
            min_seals=min_seals,
            min_margin_mm=margin,
            peak_utilization=row["peak_powered_utilization"],
            final_center_error_mm=1000 * dy,
            yaw_error_deg=error,
            duration_s=(len(q) - 1) / 1000,
            action_sha256=hashlib.sha256(np.ascontiguousarray(ctrl)).hexdigest(),
            pose_sha256=hashlib.sha256(np.ascontiguousarray(q[:, AJ])).hexdigest(),
            pads_mm=movements * 1000,
            trace=q[::100, -7:-5].copy(),
        )


def distribution(records, final=True):
    from scipy.spatial.distance import pdist

    if not records:
        raise ValueError("Empty batch")
    ends = np.asarray([m["front_endpoints_mm"] for m in records])
    angles = np.asarray([m["tilt_deg"] for m in records])
    positions = np.asarray([m["start_xy_yaw"] for m in records])
    motion = np.asarray([m["pads_mm"] for m in records]).reshape(len(records), -1)
    # Millimetre RMS Euclidean separation on 101 samples per phase.
    pairs = pdist(motion) / np.sqrt(202)
    poses = Counter(m["orientation"] for m in records)
    faces = Counter(m["label_face"] for m in records)
    checks = {
        "in_band": bool(abs(ends).max() <= 300.000001 and abs(angles).max() <= 30.000001),
        "distinct_starts": len(set(map(tuple, positions))) == len(records),
        "distinct_commands": len({m["action_sha256"] for m in records}) == len(records),
        "distinct_joint_paths": len({m["pose_sha256"] for m in records}) == len(records),
        "distinct_pad_paths": not len(pairs) or bool(pairs.min() > 0),
    }
    if final:
        groups = [[m for m in records if m["id"] == key] for key, _ in CARTONS]
        checks.update(
            complete=sorted(m["slot"] for m in records) == list(SLOTS),
            unique_xy_mm=len(np.unique(np.rint(positions[:, :2] * 1000), axis=0)) == len(records),
            per_model=Counter(m["id"] for m in records) == {k: 20 for k, _ in CARTONS},
            orientations=len(poses) == 3,
            panels=len(faces) == 4,
            both_sides=bool(ends.mean(1).min() < 0 < ends.mean(1).max()),
            per_model_both_sides=all(
                any(m["front_center_mm"] < 0 for m in group)
                and any(m["front_center_mm"] > 0 for m in group)
                for group in groups
            ),
            per_model_three_orientations=all(
                len({m["orientation"] for m in group}) == 3 for group in groups
            ),
            per_model_multiple_panels=all(
                len({m["label_face"] for m in group}) >= 2 for group in groups
            ),
        )
    return {
        "total": len(records),
        "passed": all(checks.values()),
        "checks": checks,
        "orientations": poses,
        "panels": faces,
        "unique_xy_mm": len(np.unique(np.rint(positions[:, :2] * 1000), axis=0)),
        "endpoint_mm": [float(ends.min()), float(ends.max())],
        "tilt_deg": [float(angles.min()), float(angles.max())],
        "center_mm": [float(ends.mean(1).min()), float(ends.mean(1).max())],
        "rms_pad_separation_mm": np.percentile(pairs, [0, 50, 100]).tolist()
        if len(pairs)
        else None,
        "min_margin_mm": min(m["min_margin_mm"] for m in records),
        "min_seals": min(m["min_seals"] for m in records),
        "max_final_center_error_mm": max(abs(m["final_center_error_mm"]) for m in records),
        "max_yaw_error_deg": max(abs(m["yaw_error_deg"]) for m in records),
        "duration_s": sum(m["duration_s"] for m in records),
    }


def summarize(root, rows, records, *, final=True):
    from .plot import plots

    stats = distribution(records, final)
    if final:
        stats["suction_recovery"] = quota.audit(root, rows, load(root / "settings.json"))
        print("Verified suction recoveries", stats["suction_recovery"], flush=True)
    stats["models"] = {
        key: distribution(sub, False)
        for key, _ in CARTONS
        if (sub := [m for m in records if m["id"] == key])
    }
    simple = [{k: v for k, v in m.items() if k not in ("pads_mm", "trace")} for m in records]
    save(root / "distribution.json", dict(stats, episodes=simple))
    with (root / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(simple[0]))
        writer.writeheader()
        writer.writerows(simple)
    if not stats["passed"]:
        raise ValueError(stats["checks"])
    plots(root, records)
    if final:
        save(root / "batch.json", {"passed": True, "total": len(rows), "episodes": rows,
                                  "suction_recovery": stats["suction_recovery"]})
        save(
            root / "replay.json",
            {"passed": True, "episodes": [load(root / f"{k:02d}" / "replay.json") for k in SLOTS]},
        )
    return stats


def arm_paths(root, records, output):
    import arm_paths

    tracks = []
    for m in records:
        k = m["slot"]
        tr = arm_paths.read(root / f"{k:02d}", k)
        tr["name"] = m["name"]
        tr["scan"] = m["id"]
        tracks.append(tr)
    arm_paths.write(output, tracks)
    if len(tracks) == 200:
        for i in range(10):
            batch = tracks[i::10]
            arm_paths.write(
                output / "models" / f"{i + 1:02d}",
                [dict(t, color=arm_paths.color(j + 1)) for j, t in enumerate(batch)],
            )
