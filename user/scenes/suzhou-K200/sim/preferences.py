"""Scene-local rollout and rendering preferences. Legacy entry points read the same manifest."""
import argparse
from dataclasses import asdict, dataclass
import math
import os
from functools import cache
import json
from pathlib import Path

from foundation.scene import Scene


@dataclass(frozen=True)
class FinalAlignment:
    """Accept a stable carton within both world-frame limits, including the edges."""
    center_tolerance_m: float
    yaw_tolerance_deg: float

    def __post_init__(self):
        for key, value in self.snapshot().items():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid rollout.final_alignment.{key}")
        if self.yaw_tolerance_deg > 180:
            raise ValueError("Yaw tolerance cannot exceed a half turn")

    def snapshot(self):
        return asdict(self)

    def accepts(self, dy_m, yaw_error_deg):
        if not (math.isfinite(dy_m) and math.isfinite(yaw_error_deg)):
            return False
        # Quaternion conversion and subtracting two absolute positions can
        # round an exact boundary outwards by a few floating-point units.
        return bool(abs(dy_m) <= self.center_tolerance_m + 1e-12 and
                    abs(math.remainder(yaw_error_deg, 360.)) <= self.yaw_tolerance_deg + 1e-12)


LEGACY_ALIGNMENT = FinalAlignment(.004, .5)


def suction_recovery_ratio(value=None):
    """Share a tenpack CLI override with spawned workers and replacement attempts."""
    if value is None:
        override = os.environ.get("K200_SUCTION_RECOVERY_RATIO")
        if override is None:
            manifest = Path(__file__).resolve().parents[1] / "scene.json"
            value = json.loads(manifest.read_text())["rollout"]["suction_recovery_ratio"]
        else:
            value = float(override)
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("rollout.suction_recovery_ratio must be a fraction in [0, 1]")
    return float(value)


def final_alignment(ev=None):
    """Freeze thresholds per trajectory so a later preference edit cannot relabel it."""
    if ev is not None and 'final_alignment' in ev:
        values = ev['final_alignment']
    else:
        manifest = Path(__file__).resolve().parents[1] / "scene.json"
        values = json.loads(manifest.read_text())['rollout']['final_alignment']
    if not isinstance(values, dict) or set(values) != {'center_tolerance_m', 'yaw_tolerance_deg'}:
        raise ValueError('Expected center_tolerance_m and yaw_tolerance_deg in rollout.final_alignment')
    return FinalAlignment(**values)


@cache
def rendering():
    return Scene.load(Path(__file__).resolve().parents[1]).rendering()


def _rollout_flag(name):
    manifest = Path(__file__).resolve().parents[1] / "scene.json"
    value = json.loads(manifest.read_text())['rollout'][name]
    if not isinstance(value, bool):
        raise ValueError(f"rollout.{name} must be a boolean")
    return value


def auto_kvdb():
    return _rollout_flag('auto_kvdb')


def add_arm_paths_option(parser):
    parser.add_argument('--arm-paths', action=argparse.BooleanOptionalAction, default=None,
                        help='Save interactive 3D arm paths and a PNG in the rollout directory')


def wants_arm_paths(args):
    if args.arm_paths is not None:
        return args.arm_paths
    return not getattr(args, 'verify', False) and _rollout_flag('auto_arm_paths')


def write_arm_paths(args, folder):
    if wants_arm_paths(args):
        from arm_paths import export
        export(folder)


def add_kvdb_option(parser):
    parser.add_argument('--kvdb', action=argparse.BooleanOptionalAction, default=None,
                        help='Export a two-camera Marvin v3 dataset (scene default for new batches)')


def wants_kvdb(args):
    if args.kvdb is not None:
        return args.kvdb
    return not getattr(args, 'verify', False) and auto_kvdb()


def prepare_head():
    """Build the head camera before starting a pool of rollout workers."""
    import shutil
    import subprocess
    root = Path(__file__).resolve().parent
    if shutil.which('xcrun') and subprocess.run(
            ['xcrun', '--find', 'clang++'], capture_output=True).returncode == 0:
        subprocess.run(['sh', 'photo/build.sh'], cwd=root, check=True)
    else:
        subprocess.run(['shasum','-a','256','-c','--quiet','photo/prebuilt.sha256'], cwd=root, check=True)
        (root/'work/photo').mkdir(parents=True,exist_ok=True)
        shutil.copy2(root.parent/'vendor/runtime/head-macos-arm64.dylib',root/'work/photo/head.dylib')
