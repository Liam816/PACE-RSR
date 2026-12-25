"""Resolve execution policy separately from the scene and camera configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys

_INTS = {"physics_workers", "render_workers", "render_threads", "encoder_threads"}
_LIMITS = {"cpu_limit", "memory_limit"}
_FIELDS = _INTS | _LIMITS | {"backend", "devices", "encoder"}
_ARTIFACTS = ("psr_optix.so", "psr_optix.ptx")


def _value(key, value):
    if key in _INTS:
        if isinstance(value, bool) or not str(value).isdecimal() or not 1 <= int(value) <= 256:
            raise ValueError(f"{key} must be an integer in 1..256")
        return str(int(value))
    if key in _LIMITS:
        if type(value) not in (str, float, int) or not 0 < float(value) <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
        return str(float(value))
    if key == "devices":
        ids = value.split(",") if isinstance(value, str) else value
        if not isinstance(ids, list) or not ids or any(not str(i).isdecimal() for i in ids):
            raise ValueError("devices must list CUDA ordinals, e.g. 0,1")
        ids = list(map(int, ids))
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate CUDA device")
        return ",".join(map(str, ids))
    choices = ("auto", "optix", "embree") if key == "backend" else ("x264", "nvenc")
    if value not in choices:
        raise ValueError(f"{key} must be one of {choices}")
    return value


def resolve(root, *, config=None, backend=None, devices=None, encoder=None, environ=None):
    """CLI > environment > machine-local JSON > conservative defaults."""
    source = os.environ if environ is None else environ
    config = config or source.get("PSR_RUNTIME")
    path = Path(config).expanduser() if config else root / "runtime.local.json"
    raw = json.loads(path.read_text(encoding="utf8")) if config or path.exists() else {}
    if not isinstance(raw, dict) or set(raw) - _FIELDS:
        raise ValueError(f"Expected runtime object with keys {sorted(_FIELDS)} in {path}")
    options = {"backend": "auto", "encoder": "x264"}
    if sys.platform == "darwin":
        options.update(cpu_limit=0.7, memory_limit=0.7)
    options.update(raw)
    for key in _FIELDS:
        if "PSR_" + key.upper() in source:
            options[key] = source["PSR_" + key.upper()]
    for key, value in (("backend", backend), ("devices", devices), ("encoder", encoder)):
        if value is not None:
            options[key] = value
    env = {"PSR_" + k.upper(): _value(k, v) for k, v in options.items()}
    ready = sys.platform == "linux" and all((root / "sim/work" / f).is_file() for f in _ARTIFACTS)
    if env["PSR_BACKEND"] == "auto":
        # Never allocate an accelerator just because there is one on this host.
        env["PSR_BACKEND"] = "optix" if ready and "PSR_DEVICES" in env else "embree"
    if env["PSR_BACKEND"] == "optix" and not ready:
        raise ValueError(f"OptiX requires Linux and built artifacts. Run ./psr build-optix {root.name}")
    if env["PSR_ENCODER"] == "nvenc" and sys.platform != "linux":
        raise ValueError("NVENC requires a Linux NVIDIA host and an enabled FFmpeg")
    if env["PSR_BACKEND"] == "optix" or env["PSR_ENCODER"] == "nvenc":
        env.setdefault("PSR_DEVICES", "0")
        env["PSR_DEVICE"] = env["PSR_DEVICES"].split(",")[0]
    return env


def build_optix(root):
    """Compile the generic backend, with an optional scene-owned material extension."""
    script = Path(__file__).parent / "rendering/backends/optix/build.sh"
    args = ["sh", str(script), str(root / "sim/work")]
    extension = json.loads((root / "scene.json").read_text()).get("optix_materials")
    if extension is not None:
        if not isinstance(extension, str) or Path(extension).is_absolute():
            raise ValueError("Expected a scene-relative optix_materials directory")
        path = (root / extension).resolve()
        if not path.is_relative_to(root) or not path.is_dir():
            raise ValueError("Invalid optix_materials directory")
        args.append(str(path))
    return subprocess.run(args).returncode


def doctor(root, env, probe=False):
    """Inspect without opening a CUDA context unless explicitly asked to."""
    from .runtime import ffmpeg_dir, native_library
    paths = [root / ".venv/bin/python", ffmpeg_dir(root) / "ffmpeg",
             native_library(root / "sim/work", "camera")]
    if env["PSR_BACKEND"] == "optix":
        paths.extend(root / "sim/work" / name for name in _ARTIFACTS)
    print(platform.system(), platform.machine(), root)
    for k, v in sorted(env.items()):
        print(f"{k}={v}")
    for path in paths:
        print("OK" if path.is_file() else "MISSING", path)
    if probe and (env["PSR_BACKEND"] == "optix" or env["PSR_ENCODER"] == "nvenc"):
        from .execution.devices import reservation
        from .rendering.backends import optix
        devices = tuple(map(int, env["PSR_DEVICES"].split(",")))
        with reservation(devices):
            for ordinal in devices:
                if env["PSR_BACKEND"] == "optix":
                    optix.probe(root / "sim/work", ordinal)
                    print("OptiX OK", ordinal)
                if env["PSR_ENCODER"] == "nvenc":
                    from .video import probe_nvenc
                    probe_nvenc(ffmpeg_dir(root) / "ffmpeg", ordinal)
                    print("NVENC OK", ordinal)
    return int(any(not p.is_file() for p in paths))
