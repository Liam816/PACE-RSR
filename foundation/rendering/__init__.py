"""Backend-neutral rendering of MuJoCo geometry with lazy native dependencies."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .renderer import Renderer
    from .studio import Studio

__all__ = ['Renderer', 'Studio']


def __getattr__(name):
    """Leave command discovery usable before the native dependencies are installed."""
    if name == 'Renderer':
        from .renderer import Renderer
        return Renderer
    if name == 'Studio':
        from .studio import Studio
        return Studio
    raise AttributeError(name)
