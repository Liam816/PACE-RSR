"""Scene-local rendering preferences. Legacy entry points read the same manifest."""
import argparse
from functools import cache
import json
from pathlib import Path

from foundation.scene import Scene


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
