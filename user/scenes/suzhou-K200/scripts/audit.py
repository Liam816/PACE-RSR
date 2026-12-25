"""Check imported code, native libraries and an in-memory dual-camera reset."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import sysconfig
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT/'sim'
if not __debug__ or Path(sys.prefix).resolve() != ROOT/'.venv':
    raise SystemExit('Run .venv/bin/python -I scripts/audit.py after setup and build')
sys.path.insert(0, str(SIM))
import cv2
import numpy as np
from build import DEFORM, SCENE
from live import Simulation
from verify import verify_assets
from fonts import font
from foundation.runtime import native_library
from foundation.runtime.native import embree_root


def native_images():
    if sys.platform == 'linux':
        # Include executable, file-backed mappings only. Paths can contain spaces.
        maps = Path('/proc/self/maps').read_text().splitlines()
        rows = (line.split(None, 5) for line in maps)
        return {Path(row[5]).resolve() for row in rows
                if len(row) == 6 and 'x' in row[1] and row[5].startswith('/')}
    dyld = ct.CDLL(None)
    name = dyld._dyld_get_image_name
    name.argtypes, name.restype = [ct.c_uint32], ct.c_char_p
    return {Path(os.fsdecode(name(i))).resolve() for i in range(dyld._dyld_image_count())}


def system_python(path):
    # Linux venv uses its base interpreter and stdlib, never global packages.
    if sys.platform != 'linux' or {'site-packages', 'dist-packages'} & set(path.parts):
        return False
    stdlib = Path(sysconfig.get_path('stdlib')).resolve()
    return (path == Path(sys.executable).resolve() or path.is_relative_to(stdlib)
            or (path.parent == stdlib.parent and path.name.startswith('libpython')))


def main():
    assets = verify_assets()
    if not SCENE.exists():
        raise SystemExit('Run ./reproduce.sh --mode simulate with the same cup switch first')
    sim = Simulation()
    sim.control('pause', None)
    frames = []
    for t in (0., 8., 8.401, 0.):
        sim.control('seek' if t else 'reset', t)
        stamp, jpg = sim.frame(-1)
        data = json.loads(unquote(stamp))
        assert abs(data['t']-t) < 1e-7 and data['deform'] == DEFORM
        if DEFORM and t == 8.401:
            assert not data['vacuum'] and data['compression_mm'][1] > 0
        if not DEFORM:
            assert not any(data['compression_mm']) and not any(data['lateral_mm'])
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (480,1280,3) and image.std() > 10
        frames.append(jpg)
    assert frames[0] == frames[-1] and frames[0] != frames[1]

    imported = {Path(module.__file__).resolve() for module in list(sys.modules.values())
                if getattr(module, '__file__', None) and not module.__file__.startswith('<')}
    shared = ROOT.parents[2] / "foundation"
    foreign = [p for p in imported if not (p.is_relative_to(ROOT) or p.is_relative_to(shared)
                                            or system_python(p))]
    assert not foreign, foreign
    loaded = native_images()
    local = {p for p in loaded if p.is_relative_to(ROOT)}
    if sys.platform == 'linux':
        system = (Path('/usr/lib'), Path('/usr/lib64'), Path('/lib'), Path('/lib64'))
    else:
        system = (Path('/System/Library'), Path('/usr/lib'), Path('/System/Volumes/Preboot/Cryptexes/OS'))
    prefix = embree_root()
    embree = {p for p in loaded if p.is_relative_to(prefix) and p.name.startswith('libembree3')}
    external = [p for p in loaded - local - embree if not system_python(p)
                and not any(p.is_relative_to(folder) for folder in system)]
    assert not external, external
    assert native_library(SIM/'work', 'camera') in local
    assert embree, 'Expected Embree 3 from the configured runtime'
    try:
        face = font(32).getname()
    except RuntimeError:
        if sys.platform != 'linux':
            raise
        face = None
    print(json.dumps(dict(deformation=DEFORM, assets=len(assets), local_module_files=len(imported),
                          local_native_libraries=len(local), foreign_files=len(foreign)+len(external),
                          dual_frames=len(frames), reset_identical=True, font=face),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
