"""Reproducible full-task collection of 20 trajectories each for ten K200 cartons."""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from preferences import (
    add_arm_paths_option,
    add_kvdb_option,
    final_alignment,
    wants_arm_paths,
    wants_kvdb,
)
from turn_box import dynamics
from rgbd9 import assets, pipeline
from rgbd9.align import PROFILE
from turn_box import kvdb
from turn_box.batch import save

from . import cameras, collect, dataset, original, quota, report, spacing


def sample_slot(task):
    root, work, k, seed = task
    if k % 10:
        return collect.collect((root, k, seed, 48))
    return original.collect((work, k // 10, 2026122500 + seed - collect.SEED, 32)) is not None


def check_slot(task):
    folder, force = task
    row = report.verify(folder, force)
    measured = report.metrics(folder, row)
    print("Physics verified", folder.name, flush=True)
    return row, measured


def complete(root, workers, *, verify=False, paths=True):
    tasks = [(root / f"{k:02d}", verify) for k in report.SLOTS]
    with ProcessPoolExecutor(workers) as pool:
        rows, records = zip(*pool.map(check_slot, tasks), strict=True)
    limits = report.load(root / "settings.json").get("final_alignment")
    if any(row["events"].get("final_alignment") != limits for row in rows):
        raise ValueError("Different final alignment settings within batch")
    stats = report.summarize(root, rows, records)
    print("Distribution", stats["checks"], flush=True)
    if paths:
        report.arm_paths(root, records, root)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, help="Output directory relative to sim/")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--render-jobs", type=int, default=2)
    p.add_argument("--seed", type=int, default=collect.SEED)
    p.add_argument("--suction-recovery-ratio", type=float,
                   help="Fraction of the 200 accepted slots with suction recovery, in steps of 0.005")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument(
        "--verify", action="store_true", help="Repeat full 1 kHz physics replay and check coverage"
    )
    add_arm_paths_option(p)
    add_kvdb_option(p)
    args = p.parse_args()
    if min(args.jobs, args.render_jobs) < 1 or args.seed < 0:
        p.error("Use positive job counts and a nonnegative seed")
    root = (args.folder or collect.ROOT).resolve()
    if args.resume or args.verify:
        if not root.exists():
            p.error("Cannot resume absent directory")
    elif root.exists():
        if args.folder:
            p.error("Use --resume for an existing directory")
        root = root.with_name(root.name + datetime.now().strftime("-%Y%m%d-%H%M%S"))
    if root.parent != assets.SIM / "results":
        p.error("Choose a folder in sim/results so installed MJCF assets resolve correctly")
    work = assets.SIM / "work" / f"{root.name}-original"
    if root == collect.ROOT:
        work = original.OUTPUT
    target = root.parent / "kvdb" / f"marvin_{root.name}_kvdb"
    settings = {
        "seed": args.seed,
        "cartons": [k for k, _ in report.CARTONS],
        "per_carton": 20,
        "seam_band_mm": 300,
        "tilt_limit_deg": 30,
        "dynamics_model": dynamics.VERSION,
        "mass_range_kg": list(dynamics.MASS_RANGE),
        "mass_assumed": True,
        "original_first_seed": 2026122500 + args.seed - collect.SEED,
    }
    # Verification uses the capture-time limits. Resuming generation must
    # never mix previously accepted samples with a new operator preference.
    saved = report.load(root / "settings.json") if (root / "settings.json").exists() else None
    if (args.resume or args.verify) and saved is None:
        p.error("Cannot resume or verify without settings.json")
    try:
        if args.verify:
            plan = quota.saved_plan(saved)
            if args.suction_recovery_ratio is not None and args.suction_recovery_ratio != (
                    plan["ratio"] if plan else 0.):
                p.error("Use the recorded suction recovery ratio for verification")
        else:
            plan = quota.settings(args.seed, args.suction_recovery_ratio)
    except ValueError as exc:
        p.error(str(exc))
    if plan is not None:
        settings["suction_recovery"] = plan
        print("Suction recovery targets", plan["counts"], flush=True)
    if args.verify and saved is not None:
        if "final_alignment" in saved:
            settings["final_alignment"] = final_alignment(saved).snapshot()
    else:
        settings["final_alignment"] = final_alignment().snapshot()
    if saved is not None and saved != settings:
        p.error("Mismatch with settings.json")
    if not args.verify:
        os.environ["K200_SUCTION_RECOVERY_RATIO"] = str(plan["ratio"])
    if wants_kvdb(args):
        kvdb.label_python()
    pipeline.prepare(None, args.verify)
    root.mkdir(parents=True, exist_ok=True)
    save(root / "settings.json", settings)
    for src in (PROFILE, PROFILE.with_name("alignment.jpg")):
        dest = root / src.name
        if not dest.exists():
            shutil.copy2(src, dest)
        elif dest.read_bytes() != src.read_bytes():
            raise ValueError(f"Changed camera profile: {src}")
    print("Running", root, flush=True)
    if not args.verify:
        for directory in (root, work):
            (directory / "attempts").mkdir(parents=True, exist_ok=True)
        todo = [(root, work, k, args.seed) for k in report.SLOTS]
        with ProcessPoolExecutor(args.jobs) as pool:
            status = list(pool.map(sample_slot, todo))
        cameras.install(root, work)
        for path in (work / "attempts").glob("*.json"):
            shutil.copy2(path, root / "attempts" / ("original-" + path.name))
        if not all(status):
            raise RuntimeError(
                f"Not filled: {[k for k, ok in zip(report.SLOTS, status) if not ok]}"
            )
        spacing.deduplicate(root, args.seed)
    complete(root, args.jobs, verify=args.verify, paths=wants_arm_paths(args))
    if wants_kvdb(args):
        with ProcessPoolExecutor(args.render_jobs) as pool:
            list(pool.map(cameras.camera, [root / f"{k:02d}" for k in report.SLOTS]))
        dataset.export(root, target)
    print("Verified 200 episodes", root, flush=True)


if __name__ == "__main__":
    main()
