"""Backend selection is independent of camera calibration and quality profiles."""
from importlib import import_module
import os
from pathlib import Path

from .api import RenderSession

_PLUGINS = {
    "embree": "foundation.rendering.backends.embree",
    "optix": "foundation.rendering.backends.optix",
}


def register(name, module):
    """Register a lazy backend in the current interpreter before opening sessions."""
    if not name.isidentifier() or name in _PLUGINS or name == "auto":
        raise ValueError(f"Invalid or duplicate rendering backend {name!r}")
    _PLUGINS[name] = module


def selected():
    name = os.environ.get("PSR_BACKEND", "embree")
    if name not in _PLUGINS:
        raise ValueError(f"Unknown or unresolved PSR_BACKEND {name!r}")
    return name


def create_session(*, library_dir, wrist=False, backend=None, device=None) -> RenderSession:
    name = backend or selected()
    if name not in _PLUGINS:
        raise ValueError(f"Unknown rendering backend {name!r}")
    if device is None:
        device = int(os.environ.get("PSR_DEVICE", os.environ.get("PSR_DEVICES", "0").split(",")[0]))
    if type(device) is not int or device < 0:
        raise ValueError("Expected a nonnegative device ordinal")
    plugin = import_module(_PLUGINS[name])
    return plugin.create_session(library_dir=Path(library_dir).resolve(), device=device, wrist=wrist)
