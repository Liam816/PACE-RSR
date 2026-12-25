"""Check and publish all ten carton identities in one Marvin v3 KVDB."""

from zipfile import ZipFile

from photo import sensors
from photo.engine import sha
from turn_box import dynamics
from rgbd9 import dataset
from turn_box import kvdb_dataset, parcel

from . import original, quota, report


def inspect(folder, row):
    k = int(folder.name)
    if k % 10:
        return dataset.inspect_scan(folder, row, full=True)
    original.check_slot(folder, row)
    model = {"index": 10, "id": original.ID, "name": report.CARTONS[9][1]}
    info = {
        "slot": folder.name,
        "scan": model,
        "events": row["events"],
        "task": "dual_arm_turn_and_center",
        "seed": row["seed"],
        "grip_face": row["grip_face"],
        "label_face": row["label_face"],
        "label": parcel.label(row["label_face"]),
        "route": row["route"],
        "turn_deg": float(row["rotation"]),
        "min_transport_seals": row["checks"]["loaded"]["min_seals"],
        "infeed": report.load(folder / "placement.json")["infeed"],
    }
    return info, row["events"]["return_start_i"]


def export(root, target):
    batch = report.load(root / "batch.json")
    rows = batch["episodes"]
    stats = report.load(root / "distribution.json")
    replay = report.load(root / "replay.json")
    if not (
        stats["passed"]
        and replay["passed"]
        and len(rows) == len(stats["episodes"]) == len(replay["episodes"]) == 200
    ):
        raise ValueError("Require 200 successful, replayed trajectories")
    settings = report.load(root / "settings.json") if (root / "settings.json").is_file() else {}
    recovery = None
    if "suction_recovery" in settings:
        recovery = quota.audit(root, rows, settings)
        if stats.get("suction_recovery") != recovery or batch.get("suction_recovery") != recovery:
            raise ValueError("Mismatched suction recovery quota")
    elif any("suction_recovery" in row["events"] for row in rows):
        raise ValueError("Missing suction recovery plan")
    for k, row in enumerate(rows, 1):
        folder = root / f"{k:02d}"
        if row.get("dynamics", {}).get("model") != dynamics.VERSION:
            raise ValueError(f"Missing randomized dynamics in {folder}")
        if report.load(folder / "replay.json") != replay["episodes"][k - 1]:
            raise ValueError(f"Mismatched replay {folder}")
        if replay["episodes"][k - 1].get("suction_recovery") != row.get("suction_recovery"):
            raise ValueError(f"Recovery replay mismatch {folder}")
        if stats["episodes"][k - 1]["id"] != report.CARTONS[(k - 1) % 10][0]:
            raise ValueError(f"Incorrect model assignment {folder}")
    simulation = {
        "source": "Suzhou K200",
        "task_type": "label_turn_square",
        "dynamics_model": dynamics.VERSION,
        "mass_range_kg": list(dynamics.MASS_RANGE),
        "mass_assumed": True,
        "physics_hz": 1000,
        "initial_poses": {k: v for k, v in stats.items() if k != "episodes"},
    }
    if recovery is not None:
        simulation["suction_recovery"] = recovery
    cached = target.exists()
    if not cached:
        kvdb_dataset.publish(
            root,
            target,
            rows,
            task=dataset.TASK,
            simulation=simulation,
            inspect=inspect,
            render_missing=False,
        )
    meta = report.load(target / "conversion_meta.json")
    if meta["simulation"].get("visual_alignment") != sensors.alignment():
        raise ValueError(f"Different camera profile at {target}")
    if meta["simulation"].get("suction_recovery") != recovery:
        raise ValueError(f"Different suction recovery quota in {target}")
    episodes = meta["simulation"]["episodes"]
    for k, item in enumerate(episodes, 1):
        folder = root / f"{k:02d}"
        row = rows[k - 1]
        if (item.get("suction_recovery") != row.get("suction_recovery")
                or item["events"].get("suction_recovery") != row["events"].get("suction_recovery")):
            raise ValueError(f"Different recovery data in {folder}")
        if cached and k % 10:
            dataset.verified_recovery(folder, row)
        if item.get("final_alignment") != rows[k-1]["events"].get("final_alignment"):
            raise ValueError(f"Different final alignment settings: {folder}")
        if any(item["alignment"][key] != sensors.check_signature(folder, key)["alignment"]
               or sha(path) != item["camera_sha256"][key]
               for key, path in kvdb_dataset.prepare_cameras(folder, False).items()):
            raise ValueError(f"Camera payload changed: {folder}")
        if (
            item["trajectory_sha256"]
            != report.load(folder / "video.json")["sha256"]["trajectory.npz"]
        ):
            raise ValueError(f"Another dataset already exists at {target}")
    if meta["converted_episode_count"] != len(episodes) or len(episodes) != 200:
        raise ValueError(target)
    kvdb_dataset.verify_cache(target, episodes)
    archive = root / (target.name + ".zip")
    if not archive.exists():
        kvdb_dataset.pack_dataset(target, root)
    with ZipFile(archive) as z:
        if (
            z.testzip() is not None
            or z.read(target.name + "/conversion_meta.json")
            != (target / "conversion_meta.json").read_bytes()
        ):
            raise ValueError(f"Unverified transport copy {archive}")
    return target
