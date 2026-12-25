"""Build and locate native renderer components for an isolated scene environment."""
from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def native_library(directory: Path, name: str) -> Path:
    """Resolve renderer names with the same convention at build and load time."""
    ext = {"darwin": ".dylib", "linux": ".so"}.get(sys.platform)
    if ext is None:
        raise RuntimeError(f"Unsupported native library platform: {sys.platform}")
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Expected a native library name: {name!r}")
    return Path(directory).resolve() / (name + ext)


def ffmpeg_dir(scene_root: Path) -> Path:
    """Use the scene's pinned tools or a directory explicitly set by the operator."""
    override = os.environ.get("PSR_FFMPEG_DIR")
    return (Path(override).expanduser() if override else Path(scene_root) / ".runtime/ffmpeg/bin").resolve()


def embree_root() -> Path:
    if os.environ.get("PSR_EMBREE_ROOT"):
        return Path(os.environ["PSR_EMBREE_ROOT"]).expanduser().resolve()
    module = find_spec("mitsuba")
    if module is None or not module.submodule_search_locations:
        raise RuntimeError("Install Mitsuba or set PSR_EMBREE_ROOT to an Embree 3 prefix.")
    return Path(next(iter(module.submodule_search_locations))).resolve()


def embree_flags(prefix: Path, output: Path) -> list[str]:
    """Link the exact Embree 3 binary shipped with the matching headers."""
    include = prefix / "include"
    if not (include / "embree3/rtcore.h").is_file():
        raise FileNotFoundError(f"Missing Embree 3 headers in {include}. Set PSR_EMBREE_ROOT.")
    darwin = sys.platform == "darwin"
    loader = "@loader_path" if darwin else "$ORIGIN"
    pattern = "libembree3.dylib" if darwin else "libembree3*.so*"
    for folder in (prefix, prefix / "lib", prefix / "lib64",
                   prefix / "lib/x86_64-linux-gnu", prefix.parent / "mitsuba.libs"):
        for binary in sorted(folder.glob(pattern)):
            if not binary.is_file():
                continue
            rpath = os.path.relpath(folder, output)
            link = "-lembree3" if darwin else "-l:" + binary.name
            return [f"-I{include}", f"-L{folder}", link, f"-Wl,-rpath,{loader}/{rpath}"]
    raise FileNotFoundError(f"Missing {pattern} in {prefix}. Set PSR_EMBREE_ROOT.")


def compile_library(source: Path, output: Path, name: str, *, wrist: bool = False) -> Path:
    target = native_library(output, name)
    target.parent.mkdir(exist_ok=True, parents=True)
    # A random staging path in LC_ID_DYLIB would invalidate identical renders.
    options = (["-dynamiclib", "-install_name", "@rpath/" + target.name]
               if sys.platform == "darwin" else ["-fPIC", "-shared", "-pthread"])
    if wrist:
        options.append("-DPSR_WRIST")
    flags = embree_flags(embree_root(), target.parent)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / target.name
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffast-math",
                        *options, str(source), *flags, "-o", str(staging)], check=True)
        staging.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("--wrist", action="store_true")
    args = parser.parse_args()
    compile_library(args.source, args.output, args.name, wrist=args.wrist)
