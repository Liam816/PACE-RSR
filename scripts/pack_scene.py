#!/usr/bin/env python3
"""Export a committed PACE-RSR scene for Linux, optionally with declared local reference inputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SHARED = ("psr", "foundation", "templates", "scripts", "tests", "README.md", "LICENSE",
          ".gitignore", ".gitattributes")


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def excluded(name, *, reference=False):
    """Return the first excluded path, keeping scene-specific viewer and model assets."""
    parts = name.split("/")
    for i, part in enumerate(parts):
        if (part in {".venv", ".runtime", ".cache", "__pycache__", "node_modules"}
                or (not reference and i and parts[i-1] == "sim" and part in {"work", "results"})
                or ("vendor" in parts[:i] and (part.startswith("macos-") or "-macos-" in part))):
            return "/".join(parts[:i+1])
    return None


def inventory(root, commit, scene):
    entries = {}
    scenes = set()
    for record in git(root, "ls-tree", "-rlz", commit).split(b"\0"):
        if not record:
            continue
        info, raw = record.split(b"\t", 1)
        mode, _, _, size = info.split()
        name = raw.decode("utf-8")
        match = re.fullmatch(r"user/scenes/([A-Za-z0-9][A-Za-z0-9_.-]*)/scene\.json", name)
        if match:
            scenes.add(match.group(1))
        entries[name] = mode, size
    if scene is None and len(scenes) == 1:
        scene, = scenes
    if scene not in scenes:
        raise ValueError(f"Choose a committed scene from {sorted(scenes)}")
    prefix = f"user/scenes/{scene}"
    roots, omit, files = set(), set(), {}
    for name, (mode, size) in entries.items():
        top = prefix if name.startswith(prefix + "/") else name.partition("/")[0]
        if top not in SHARED and top != prefix:
            continue
        roots.add(top)
        skip = excluded(name)
        if skip:
            omit.add(skip)
            continue
        if mode not in (b"100644", b"100755"):
            raise ValueError(f"Unsupported Git entry (symlink or submodule): {name}")
        files[name] = int(size)
    paths = sorted(roots) + [":(exclude,literal)" + p for p in sorted(omit)]
    return scene, paths, files


def references(root, commit, scene, tracked):
    prefix = f"user/scenes/{scene}"

    def config(name):
        path = f"{prefix}/config/{name}.json"
        if path not in tracked:
            raise ValueError(f"Missing committed config: {path}")
        return json.loads(git(root, "show", f"{commit}:{path}"))

    spec = config("portable-inputs")
    if not isinstance(spec, dict):
        raise ValueError("Expected an object in portable-inputs.json")
    group = spec.get("reference_group")
    if group is not None and (not isinstance(group, str) or not group):
        raise ValueError("Expected a nonempty reference_group name")
    registry = config("reference") if group else {}
    pins = registry.get(group) if group and isinstance(registry, dict) else {}
    if not isinstance(registry, dict) or not isinstance(pins, dict):
        raise ValueError(f"Unknown reference group: {group}")
    items = spec.get("files")
    if not isinstance(items, list) or not items:
        raise ValueError("portable-inputs.json requires a nonempty files list")
    result = {}
    for item in items:
        if (not isinstance(item, str) or not item or "\\" in item
                or any(part in ("", ".", "..") for part in item.split("/"))):
            raise ValueError(f"Invalid reference path: {item!r}")
        name = f"{prefix}/{item}"
        path = root / name
        if excluded(name, reference=True) or ".git" in item.split("/"):
            raise ValueError(f"Excluded reference path: {name}")
        if name in result or name in tracked:
            raise ValueError(f"Duplicate reference or tracked-file override: {name}")
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Reference must be a regular file without symlinks: {name}")
        result[name] = pins.get(item, pins.get(path.name))
    return result


def copy_tracked(root, commit, paths, files, archive):
    """Stream git archive directly into the compressed output, checking completeness."""
    remaining = files.copy()
    with subprocess.Popen(["git", "archive", "--format=tar", commit, "--", *paths],
                          cwd=root, stdout=subprocess.PIPE) as process:
        with process.stdout, tarfile.open(fileobj=process.stdout, mode="r|") as source:
            for entry in source:
                if entry.isdir():
                    continue
                if not entry.isfile() or remaining.pop(entry.name, None) != entry.size:
                    raise ValueError(f"Unexpected archive member: {entry.name}")
                archive.addfile(entry, source.extractfile(entry))
        if process.wait():
            raise ValueError("git archive failed")
    if remaining:
        raise ValueError(f"Missing committed file from git archive: {next(iter(remaining))}")


class DigestReader:
    def __init__(self, source):
        self.source = source
        self.sha = hashlib.sha256()

    def read(self, size):
        data = self.source.read(size)
        self.sha.update(data)
        return data


def package(root, scene=None, output=None, include_reference=False):
    """With output=None, inspect Git metadata and reference hashes without building an archive."""
    root = Path(root).resolve()
    # Never package a parent checkout when launched from an unpacked deployment.
    if git(root, "rev-parse", "--show-prefix").strip():
        raise ValueError("Export must run from a PACE-RSR Git checkout")
    commit = git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    scene, paths, files = inventory(root, commit, scene)
    refs = references(root, commit, scene, files) if include_reference else {}
    manifest = dict(version=1, scene=scene, commit=commit, tracked_files=len(files),
                    tracked_bytes=sum(files.values()), references={})

    def add_references(archive=None):
        for name, expected in refs.items():
            with (root / name).open("rb") as source:
                reader = DigestReader(source)
                entry = tarfile.TarInfo(name)
                entry.size = os.fstat(source.fileno()).st_size
                if archive is not None:
                    archive.addfile(entry, reader)
                else:
                    while reader.read(1024 * 1024):
                        pass
                actual = reader.sha.hexdigest()
                if expected is not None and actual != expected:
                    raise ValueError(f"Reference SHA-256 mismatch: {name}")
                manifest["references"][name] = dict(sha256=actual, bytes=entry.size,
                                                    verified=expected is not None)

    if output is None:
        add_references()
        return manifest
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "scene.tar.gz"
        with tarfile.open(staged, "w:gz", compresslevel=3) as archive:
            add_references(archive)
            copy_tracked(root, commit, paths, files, archive)
            payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
            entry = tarfile.TarInfo("portable-manifest.json")
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
        os.link(staged, output)  # Atomic and no overwrite if a second export finished first.
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", help="Scene name, optional if HEAD contains only one scene")
    parser.add_argument("--include-reference", action="store_true",
                        help="Include files declared by HEAD's config/portable-inputs.json")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("-o", "--output", type=Path, help="New .tar.gz path")
    action.add_argument("--dry-run", action="store_true", help="Print metadata and hashes without packing")
    args = parser.parse_args()
    try:
        manifest = package(ROOT, args.scene, args.output, args.include_reference)
    except (ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
