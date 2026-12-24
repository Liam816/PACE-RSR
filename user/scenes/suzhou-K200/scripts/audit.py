"""Check imported code, native libraries and an in-memory dual-camera reset."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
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
    foreign = [p for p in imported if not (p.is_relative_to(ROOT) or p.is_relative_to(shared))]
    assert not foreign, foreign
    dyld = ct.CDLL(None)
    name = dyld._dyld_get_image_name
    name.argtypes, name.restype = [ct.c_uint32], ct.c_char_p
    loaded = {Path(os.fsdecode(name(i))).resolve() for i in range(dyld._dyld_image_count())}
    local = {p for p in loaded if p.is_relative_to(ROOT)}
    system = (Path('/System/Library'), Path('/usr/lib'), Path('/System/Volumes/Preboot/Cryptexes/OS'))
    external = [p for p in loaded-local if not any(p.is_relative_to(folder) for folder in system)]
    assert not external, external
    assert any(p.name == 'camera.dylib' for p in local)
    assert any(p.name == 'libembree3.dylib' for p in local)
    print(json.dumps(dict(deformation=DEFORM, assets=len(assets), local_module_files=len(imported),
                          local_native_libraries=len(local), foreign_files=len(foreign)+len(external),
                          dual_frames=len(frames), reset_identical=True, font=font(32).getname()),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
