"""Render each accepted simulation on its own 30 Hz clock, with resume support."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from time import sleep

import cv2

from rgbd9 import labels, render
from turn_box import batch_render, kvdb_dataset, kvdb_fisheye

from .collect import ROOT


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
                        os.link(path, tmp / path.name)
                    else:
                        shutil.copy2(path, tmp)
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
    if not (folder / "video.json").exists():
        (render.render if i else batch_render.render)(folder)
    if i:
        if not (folder / "label-video.json").is_file():
            labels.verify(i, video=True, folder=folder)
        if not labels.verified(json.loads((folder / "label-video.json").read_text()), row, video=True):
            raise ValueError(f"Failed recorded label check {folder}")
    fish = folder / "fisheye_1.mp4"
    if not fish.exists():
        kvdb_fisheye.render_fisheye(folder, fish)
    kvdb_dataset.prepare_cameras(folder, False)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--original", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--only", type=int, nargs="+")
    args = p.parse_args()
    root = args.root.resolve()
    slots = args.only or range(1, 201)
    failed, done = set(), set()
    while True:
        if args.original:
            install(root, args.original)
        waiting = 0
        for k in slots:
            folder = root / f"{k:02d}"
            if k in failed or k in done:
                continue
            if not (folder / "summary.json").exists():
                waiting += 1
                continue
            try:
                if claim(folder):
                    done.add(k)
                else:
                    waiting += 1
            except (
                ValueError,
                AssertionError,
                RuntimeError,
                OSError,
                cv2.error,
                subprocess.SubprocessError,
            ):
                traceback.print_exc()
                failed.add(k)
        if not args.watch or not waiting:
            break
        sleep(15)
    if failed:
        raise SystemExit(f"Failed cameras: {sorted(failed)}")


if __name__ == "__main__":
    main()
