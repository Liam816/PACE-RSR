"""Render each accepted simulation on its own 30 Hz clock, with resume support."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import sleep

import cv2
from photo.engine import sha
from rgbd9 import labels, render
from turn_box import batch_render, kvdb_dataset, kvdb_fisheye
from turn_box.batch import save

from foundation.execution import render_devices, run_tasks

from .collect import ROOT


def copy_input(source, destination):
    if destination.exists():
        if destination.is_symlink() or sha(destination) != sha(source):
            raise ValueError(f"Changed or different source: {destination}")
        return
    # Deliberately independent of the original trajectory even on a shared disk.
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        temp = Path(work) / destination.name
        shutil.copyfile(source, temp)
        temp.rename(destination)


def stage_episode(task):
    """Copy only physics and verification evidence. Never reuse source cameras."""
    from . import report

    source, root, slot = task
    src, dst = source / f"{slot:02d}", root / f"{slot:02d}"
    if src.is_symlink() or dst.is_symlink():
        raise ValueError("Episode directories must be independent")
    row = report.load(src / "summary.json")
    if not row["success"] or row.get("slot", slot) != slot:
        raise ValueError(f"Expected an accepted tenpack slot in {src}")
    if slot % 10:
        hashes = row["sha256"]
        evidence = ("sequence.json", "label.json")
    else:
        hashes = (report.load(src / "capture-hashes.json") if (src / "capture-hashes.json").is_file()
                  else report.load(src / "video.json")["sha256"])
        evidence = ("placement.json",)
    required = ("summary.json", "scene.xml", "trajectory.npz", "replay.json", *evidence)
    if not all((src / k).is_file() for k in required):
        raise ValueError(f"Missing replay or acceptance evidence in {src}")
    dst.mkdir(exist_ok=True)
    for name in (*required, "detection.json", "table_margins.npz", "feedback.json", "capture-hashes.json"):
        if name in required or (src / name).is_file():
            copy_input(src / name, dst / name)
    for name in ("trajectory.npz", "scene.xml"):
        if hashes[name] != sha(dst / name):
            raise ValueError(f"Capture checksum mismatch: {src / name}")
    # Cached checks alone, never re-integrate commands from a different host.
    accepted = report.verify(dst)
    return accepted, report.metrics(dst, accepted)


@contextmanager
def _outputs(folder, names):
    """Publish camera metadata last. Preserve incomplete attempts on retry."""
    marker = folder / ".rendering.json"
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior != list(names):
            raise ValueError(f"Unexpected unfinished recording in {folder}")
        archived = Path(tempfile.mkdtemp(prefix="interrupted-", dir=folder))
        for name in names:
            if (folder / name).exists():
                (folder / name).rename(archived / name)
    elif any((folder / name).exists() for name in names):
        raise ValueError(f"Unverified video files in {folder}. Render to a new directory.")
    save(marker, names)
    yield
    marker.unlink()


def install(root, work):
    """The original carton uses the same directory depth for its MJCF assets."""
    for number in range(1, 21):
        source = work / f"{number:02d}"
        dest = root / f"{number * 10:02d}"
        if not (source / "placement.json").is_file() or dest.exists():
            continue
        row = json.loads((source / "summary.json").read_text())
        if not row["success"] or not json.loads((source / "placement.json").read_text())["passed"]:
            raise ValueError(source)
        with tempfile.TemporaryDirectory(dir=root) as stage:
            tmp = Path(stage)
            for path in source.iterdir():
                if path.is_file():
                    if path.suffix == ".npz":
                        try:
                            os.link(path, tmp / path.name)
                        except OSError:
                            shutil.copyfile(path, tmp / path.name)
                    else:
                        shutil.copy2(path, tmp)
            save(tmp / "capture-hashes.json",
                 {name: sha(tmp / name) for name in ("trajectory.npz", "scene.xml")})
            if not dest.exists():
                tmp.rename(dest)


def camera(folder):
    cv2.setNumThreads(1)
    slot = int(folder.name)
    i = slot % 10
    row = json.loads((folder / "summary.json").read_text())
    if not row["success"]:
        raise ValueError(folder)
    if i:
        if not (folder / "label.json").is_file():
            labels.verify(i, folder=folder)
        if not labels.verified(json.loads((folder / "label.json").read_text()), row):
            raise ValueError(f"Failed label check {folder}")
    else:
        from .original import check_slot

        check_slot(folder, row)
    marker = folder / ".rendering.json"
    interrupted = json.loads(marker.read_text()) if marker.exists() else []
    backend = os.environ.get("PSR_BACKEND", "embree")
    provenance = folder / "render-backend.json"
    if provenance.is_file():
        if json.loads(provenance.read_text())["backend"] != backend:
            raise ValueError(f"Different camera backend in {folder}. Render to a new folder.")
    else:
        # Only CPU camera pairs existed before backend metadata.
        if backend != "embree" and any((folder / f).exists() for f in ("video.json", "fisheye_1.json")):
            raise ValueError(f"Legacy CPU recording in {folder}. Render to a new folder.")
        save(provenance, {"backend": backend})
    new_head = not (folder / "video.json").exists() or "video.json" in interrupted
    if not new_head and not (folder / "head.mp4").is_file():
        raise ValueError(f"Missing published head video in {folder}")
    if new_head:
        with _outputs(folder, ("head.mp4", "head.tmp.mp4", "observations.npz", "video.json")):
            (render.render if i else batch_render.render)(folder)
    # Fail closed on a changed backend, orientation or cached observation stream.
    info = json.loads((folder / "video.json").read_text())
    if sha(folder / "observations.npz") != info["sha256"]["observations.npz"]:
        raise ValueError(f"Changed observations in {folder}")
    if i:
        if new_head or not (folder / "label-video.json").is_file():
            labels.verify(i, video=True, folder=folder)
        if not labels.verified(json.loads((folder / "label-video.json").read_text()), row, video=True):
            raise ValueError(f"Failed recorded label check {folder}")
    fish = folder / "fisheye_1.mp4"
    if not fish.exists() or "fisheye_1.json" in interrupted:
        if not new_head and not interrupted:
            kvdb_dataset.prepare_cameras(folder, False)
        with _outputs(folder, ("fisheye_1.mp4", "fisheye_1.json")):
            kvdb_fisheye.render_fisheye(folder, fish)
    paths = kvdb_dataset.prepare_cameras(folder, False)
    if not all(p.is_file() for p in paths.values()):
        raise ValueError(f"Incomplete cameras in {folder}")
    print("CAMERAS OK", slot, flush=True)


def claim(folder):
    """Workers claim independent movies. A stopped process releases its lock."""
    with (folder / ".camera.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        camera(folder)
        return True


def record(folder):
    if not claim(folder):
        raise RuntimeError(f"Camera already running in {folder}")


def _try_claim(folder):
    try:
        return claim(folder)
    except (ValueError, AssertionError, RuntimeError, OSError, cv2.error, subprocess.SubprocessError):
        traceback.print_exc()
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--original", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--render-jobs", type=int, default=os.getenv("PSR_RENDER_WORKERS"))
    args = p.parse_args()
    devices = render_devices(args.render_jobs)
    if args.render_jobs is not None and args.render_jobs <= 0:
        p.error("Use positive job counts")
    workers = args.render_jobs or len(devices) or 1
    root = args.root.resolve()
    slots = args.only or range(1, 201)
    failed, done = set(), set()
    while True:
        if args.original:
            install(root, args.original)
        todo = [root / f"{k:02d}" for k in slots if k not in done and k not in failed]
        ready = [folder for folder in todo if (folder / "summary.json").is_file()]
        waiting = len(todo) - len(ready)
        statuses = run_tasks(_try_claim, ready, workers=workers, stage="watch",
                             devices=devices, journal=root / "execution.jsonl")
        for folder, status in zip(ready, statuses, strict=True):
            if status is None:
                failed.add(int(folder.name))
            elif status:
                done.add(int(folder.name))
            else:
                waiting += 1
        if not args.watch or not waiting:
            break
        sleep(15)
    if failed:
        raise SystemExit(f"Failed cameras: {sorted(failed)}")


if __name__ == "__main__":
    main()
