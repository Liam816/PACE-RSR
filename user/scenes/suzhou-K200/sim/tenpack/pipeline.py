"""Reproducible full-task collection of 20 trajectories each for ten K200 cartons."""

import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

from photo import sensors
from preferences import (
    add_arm_paths_option,
    add_kvdb_option,
    final_alignment,
    wants_arm_paths,
    wants_kvdb,
)
from rgbd9 import assets, pipeline
from rgbd9.align import PROFILE
from turn_box import dynamics, kvdb
from turn_box.batch import save

from foundation.execution import cpu_environment, render_devices, run_tasks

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
    checked = run_tasks(check_slot, tasks, workers=workers, stage="replay", journal=root / "execution.jsonl")
    return _publish_reports(root, checked, paths)


def _publish_reports(root, checked, paths):
    rows, records = zip(*checked, strict=True)
    limits = report.load(root / "settings.json").get("final_alignment")
    if any(row["events"].get("final_alignment") != limits for row in rows):
        raise ValueError("Different final alignment settings within batch")
    stats = report.summarize(root, rows, records)
    print("Distribution", stats["checks"], flush=True)
    if paths:
        report.arm_paths(root, records, root)
    return stats


def _prepare(existing):
    # Reference assets and alignment probes precede GPU reservation. Always
    # build them on the CPU, including in a new Linux workspace.
    with cpu_environment():
        pipeline.prepare(None, existing)


def _freeze_plan(root, slots):
    # Capture quality is frozen per output. Device assignment can change on resume.
    manifest = root / "render-plan.json"
    plan = {
        "slots": slots,
        "backend": os.environ.get("PSR_BACKEND", "embree"),
        "profiles": {
            ("scan" if scan else "original"): {
                key: sensors.signature(key, scan=scan) for key in ("top", "fisheye_1")
            } for scan in {bool(k % 10) for k in slots}
        },
    }
    if manifest.exists() and report.load(manifest) != plan:
        raise ValueError("Changed camera plan. Use --render-from with a new --folder.")
    if not manifest.exists():
        save(manifest, plan)


def _render(root, slots, args, devices):
    folders = [root / f"{slot:02d}" for slot in slots]
    run_tasks(cameras.record, folders, workers=args.render_jobs, devices=devices,
              stage="render", journal=root / "execution.jsonl", retries=args.render_retries)


def _offline(p, args, root, target, devices):
    """Use an independent recording directory, even for a subset of a batch."""
    source = args.render_from.resolve()
    if not args.folder or args.verify or args.suction_recovery_ratio is not None:
        p.error("--render-from requires --folder and uses the archive's verified physics")
    if (not source.is_dir() or source == root or source in root.parents or root in source.parents):
        p.error("Select independent source and output directories")
    slots = args.only or sorted(int(d.name) for d in source.iterdir() if d.name.isdecimal())
    if not slots or len(set(slots)) != len(slots) or not set(slots).issubset(report.SLOTS):
        p.error("Select distinct tenpack slots from 1 to 200")
    slots = sorted(slots)
    full = slots == list(report.SLOTS)
    if not full and args.kvdb:
        p.error("Tenpack KVDB export needs the complete 200-slot batch")
    publish = full and wants_kvdb(args)
    manifest = root / "render-source.json"
    requested = {"source": str(source), "slots": slots}
    if args.resume and (not manifest.is_file() or report.load(manifest) != requested):
        p.error("Different source or slot set for --resume")
    if publish:
        if report.load(source / "settings.json").get("dynamics_model") != dynamics.VERSION:
            p.error("Legacy captures can be rendered with --no-kvdb")
        if not args.resume and target.exists():
            p.error("KVDB output exists. Use a new folder or --no-kvdb.")
        kvdb.label_python()
    _prepare(False)
    root.mkdir(parents=True, exist_ok=args.resume)
    if not args.resume:
        save(manifest, requested)
    _freeze_plan(root, slots)
    for profile in (PROFILE, PROFILE.with_name("alignment.jpg")):
        cameras.copy_input(profile, root / profile.name)
    if full:
        cameras.copy_input(source / "settings.json", root / "settings.json")
        (root / "attempts").mkdir(exist_ok=True)
        for journal in (source / "attempts").glob("*.json*"):
            cameras.copy_input(journal, root / "attempts" / journal.name)
    tasks = [(source, root, slot) for slot in slots]
    checked = run_tasks(cameras.stage_episode, tasks, workers=args.jobs, stage="archive",
                        journal=root / "execution.jsonl")
    if full:
        _publish_reports(root, checked, wants_arm_paths(args))
    elif args.arm_paths:
        report.arm_paths(root, [m for _, m in checked], root)
    _render(root, slots, args, devices)
    if publish:
        dataset.export(root, target)
    print(f"Rendered {len(slots)} verified episodes in {root}", flush=True)


def _deduplicate(task):
    spacing.deduplicate(*task)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, help="Output directory relative to sim/")
    p.add_argument("--jobs", type=int, default=os.getenv("PSR_PHYSICS_WORKERS", "4"))
    p.add_argument("--render-jobs", type=int, default=os.getenv("PSR_RENDER_WORKERS"))
    p.add_argument("--render-retries", type=int, default=1, help="Transient I/O retries per camera pair")
    p.add_argument("--render-from", type=Path, help="Record an already verified batch into a new folder")
    p.add_argument("--only", type=int, nargs="+", help="Subset of --render-from slots, with no KVDB")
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
    if args.only and not args.render_from:
        p.error("--only requires --render-from")
    try:
        devices = render_devices(args.render_jobs)
    except ValueError as exc:
        p.error(str(exc))
    if args.render_jobs is None:
        args.render_jobs = len(devices) or 2
    if min(args.jobs, args.render_jobs) < 1 or min(args.seed, args.render_retries) < 0:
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
    if args.render_from:
        return _offline(p, args, root, target, devices)
    if (root / "render-source.json").exists() and not args.verify:
        p.error("Reuse --render-from with --resume for an offline rendering")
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
    _prepare(args.verify)
    root.mkdir(parents=True, exist_ok=args.resume or args.verify)
    if wants_kvdb(args):
        _freeze_plan(root, list(report.SLOTS))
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
        status = run_tasks(sample_slot, todo, workers=args.jobs, stage="sample",
                           journal=root / "execution.jsonl")
        cameras.install(root, work)
        for path in (work / "attempts").glob("*.json"):
            shutil.copy2(path, root / "attempts" / ("original-" + path.name))
        if not all(status):
            raise RuntimeError(
                f"Not filled: {[k for k, ok in zip(report.SLOTS, status) if not ok]}"
            )
        run_tasks(_deduplicate, [(root, args.seed)], workers=1, stage="deduplicate",
                  journal=root / "execution.jsonl")
    complete(root, args.jobs, verify=args.verify, paths=wants_arm_paths(args))
    if wants_kvdb(args):
        _render(root, list(report.SLOTS), args, devices)
        dataset.export(root, target)
    print("Verified 200 episodes", root, flush=True)


if __name__ == "__main__":
    main()
