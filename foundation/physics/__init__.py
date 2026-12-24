"""Importing the package alone does not require a simulator installation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mujoco import MuJoCoEngine

__all__ = ["MuJoCoEngine"]


def __getattr__(name):
    if name == "MuJoCoEngine":
        from .mujoco import MuJoCoEngine
        return MuJoCoEngine
    raise AttributeError(name)
