"""One alignment contract for every exported K200 observation camera."""
from functools import lru_cache
import json

import mujoco as mj
import numpy as np

from .engine import SIM, MODELS, sha

CAMERAS = {'top': 'head', 'fisheye_1': 'front_fisheye'}
_SUPPORTED = {'head': 'photo.render.Camera', 'front_fisheye': 'photo.fisheye.Fisheye'}


def alignment():
    profile = json.loads((SIM.parent/'scene.json').read_text())['rollout']['visual_alignment']
    if profile != 'dec23':
        raise ValueError(f'Unknown rollout.visual_alignment: {profile}')
    missing = set(CAMERAS.values()) - (_SUPPORTED.keys() & MODELS.keys())
    if missing:
        raise ValueError(f'Missing visual alignment for {sorted(missing)}')
    return profile


@lru_cache(None)
def _digest(path, mtime, size):
    return sha(path)


def signature(key, scan=False):
    name = CAMERAS[key]
    paths = [SIM/'capture23/extrinsics.json',
             SIM.parent/f'data/dec23/videos/observation.images.{"head" if name=="head" else key}/chunk-000/file-000.mp4']
    if name == 'front_fisheye':
        paths.append(SIM/'photo/front-fit.json')
    elif scan:
        from rgbd9.align import PROFILE
        paths.append(PROFILE)
    return dict(profile=alignment(), version=2, camera=name, renderer=_SUPPORTED[name],
                scan=scan, calibration=MODELS[name],
                assets={p.name: _digest(p, p.stat().st_mtime_ns, p.stat().st_size) for p in paths})


def check_signature(folder, key):
    sidecar = folder/('video.json' if key == 'top' else key+'.json')
    info = json.loads(sidecar.read_text())
    if info.get('alignment') != signature(key, (folder/'summary.json').is_file() and
                                           bool(json.loads((folder/'summary.json').read_text()).get('scan'))):
        raise ValueError(f'Stale camera alignment at {sidecar}. Use a new batch directory.')
    return info


def camera(key, qpos, model, *, scan=False, registered=False):
    alignment()
    name = CAMERAS[key]
    if name == 'front_fisheye':
        from .fisheye import Fisheye, ScanFisheye
        return (ScanFisheye if scan else Fisheye)(qpos, model)
    if name != 'head':
        raise ValueError(f'Unsupported camera {name}')
    if scan:
        from rgbd9.render import ScanCamera
        return ScanCamera(qpos, model)
    from .render import Camera
    from .lighting import empty_cell as capture
    from turn_box.deck import empty_cell
    gain = 1. + .099*np.exp(-np.square((qpos[:, -6]-.54)/.235))
    for i in range(1, len(gain)):
        gain[i] = .92*gain[i-1]+.08*gain[i]
    return Camera(qpos, gain.__getitem__, cell=capture if registered else empty_cell, xml=model)


def is_scan(model):
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'carton_staples') < 0
