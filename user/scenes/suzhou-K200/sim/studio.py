"""K200 visual groups, surface finishes and workshop environment."""
from pathlib import Path

from foundation.rendering.studio import Studio as BaseStudio, float32

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'


def _finish(name, emissive):
    name = name.lower()
    metal, rough, kind = .055, .30, 0
    if any(word in name for word in ('chrome','steel','alumin','metal','plate','bracket','roller','silver','table','bench','rail','leg','beam','strut','brace','worktop','deck','mast')):
        metal,rough=.64,.32
    if 'chrome' in name:
        metal,rough=.78,.19
    if name in ('column','cad_sliding_block_link'):
        metal,rough=.45,.42
    if 'black' in name or 'dark' in name:
        metal,rough=.32,.36
    if 'rubber' in name or 'green' in name or 'cup' in name:
        metal,rough=.015,.57
    if 'blue' in name:
        metal,rough=.28,.33
    if 'lens' in name or 'glass' in name:
        metal,rough=.50,.16
    if 'light' in name or 'led_' in name or 'strip' in name or 'lamp' in name or emissive:
        kind=3
    if name.startswith('carton_'):
        metal,rough,kind=.0,.82,1
    elif name.startswith('table_transfer_01'):
        kind=2
    elif name.startswith('table_line_02'):
        kind=4
    return metal, rough, kind


class Studio(BaseStudio):
    def __init__(self, m, environment_blur=9., *, wrist=False, library_dir=None, backend=None, device=None):
        environment = ASSETS / 'empty_workshop_2k.hdr'
        super().__init__(m, library_dir=library_dir or HERE / 'work',
                         environment=environment if environment.exists() else None,
                         environment_blur=environment_blur, wrist=wrist, finish=_finish,
                         groups=(0, 1), backend=backend, device=device)
