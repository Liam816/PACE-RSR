"""Install hash-pinned Linux wheels and bind host video tools in a scene."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

RUNTIME = Path(__file__).resolve().parent


def video_tools(scene: Path) -> None:
    bindir = scene / ".runtime/ffmpeg/bin"
    override = os.environ.get("PSR_FFMPEG_DIR")
    search = os.path.abspath(os.path.expanduser(override)) if override else None
    tools: dict[str, Path] = {}
    for name in ("ffmpeg", "ffprobe"):
        exe = shutil.which(name, path=search)
        if not exe:
            raise RuntimeError(f"Cannot find {name}. Install FFmpeg or set PSR_FFMPEG_DIR.")
        tools[name] = Path(exe).resolve()
    encoders = subprocess.check_output([tools["ffmpeg"], "-hide_banner", "-encoders"], text=True)
    if " libx264 " not in encoders:
        raise RuntimeError("FFmpeg must include libx264 for the reference encoder.")
    subprocess.run([tools["ffprobe"], "-version"], check=True, stdout=subprocess.DEVNULL)
    # Old standalone tools also use .runtime/ffmpeg/bin without inheriting PATH.
    bindir.mkdir(parents=True, exist_ok=True)
    for name, exe in tools.items():
        link = bindir / name
        if link.resolve() == exe:
            continue
        if link.exists() and not link.is_symlink():
            raise RuntimeError(f"Existing binary at {link}. Use a separate Linux scene checkout.")
        with tempfile.TemporaryDirectory(dir=bindir) as tmp:
            staged = Path(tmp) / name
            staged.symlink_to(exe)
            staged.replace(link)


def environment(scene: Path, destination: Path, lock: Path, *, expose_framework: bool) -> None:
    repo = RUNTIME.parents[1]
    stamp = hashlib.sha256(lock.read_bytes())
    stamp.update(repr((scene, repo, sys.version, sys.executable, expose_framework)).encode())
    marker = destination / "psr.lock"
    python = destination / "bin/python"
    command = [str(python), "-I", "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
    if not (python.is_file() and marker.is_file() and marker.read_text().strip() == stamp.hexdigest()):
        args = ["install", "--only-binary=:all:", "--require-hashes", "-r", str(lock)]
        directory = os.environ.get("PSR_WHEELHOUSE")
        if directory:
            wheelhouse = Path(directory).expanduser().resolve()
            if not wheelhouse.is_dir():
                raise FileNotFoundError(f"Missing PSR_WHEELHOUSE {wheelhouse}")
            args.extend(["--no-index", "--find-links", str(wheelhouse)])
        if destination.exists() or destination.is_symlink():
            backup = tempfile.mkdtemp(prefix="old-venv.", dir=scene / ".runtime")
            destination.rename(Path(backup) / "env")
            print(f"PSR · Previous environment preserved in {backup}")
        subprocess.run([sys.executable, "-I", "-m", "venv", "--symlinks", destination], check=True)
        subprocess.run(command + args, check=True)
        if expose_framework:
            site = subprocess.check_output(
                [python, "-I", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
                text=True,
            )
            (Path(site.strip()) / "pace_rsr.pth").write_text(str(repo) + os.linesep)
        subprocess.run(command + ["check"], check=True)
        marker.write_text(stamp.hexdigest() + os.linesep)
    else:
        subprocess.run(command + ["check"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--extra", type=Path, help="Optional scene-specific label environment lock")
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 11):
        parser.error("Linux x86_64 requires CPython 3.11. Set PSR_PYTHON to its absolute path.")
    scene = args.scene.resolve()
    runtime = scene / ".runtime"
    runtime.mkdir(exist_ok=True)
    with (runtime / "setup.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        video_tools(scene)
        environment(scene, scene / ".venv", RUNTIME / "requirements-linux-x86_64.lock",
                    expose_framework=True)
        if args.extra:
            environment(scene, runtime / "kvdb", args.extra, expose_framework=False)


if __name__ == "__main__":
    main()
