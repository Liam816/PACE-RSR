"""Scene-local rendering preferences. Legacy entry points read the same manifest."""
from functools import cache
from pathlib import Path

from foundation.scene import Scene


@cache
def rendering():
    return Scene.load(Path(__file__).resolve().parents[1]).rendering()
