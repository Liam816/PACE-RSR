"""The boundary between scene extraction, native rendering, and camera processing.

A session owns native resources. The caller keeps mesh attributes alive until
close. Poses are row-major 3x4 transforms, distances are metres. Optional
surface passes use preallocated arrays. Importing this module requires no GPU.
"""
from typing import Any, NamedTuple, Protocol


class SurfacePass(NamedTuple):
    eye: Any
    directions: Any
    subpixel_directions: Any
    active: Any
    material_ids: Any
    object_pose: Any
    receiver: Any
    background: Any
    foreground_rgba: Any
    reflection_delta: Any
    shadow: Any


class RenderSession(Protocol):
    def start(self, hdr): ...
    def add(self, v, n, uv, vi, ni, ti, mat, tex, kind): ...
    def refit_skin(self, index): ...
    def paint(self, poses, sensor, focal, samples, rays, rgb, directions, cache_index): ...
    def close(self): ...


class SurfaceSession(RenderSession, Protocol):
    def depth(self, poses, eye, direction, dist, idx): ...
    def shade(self, inputs: SurfacePass, half=None): ...
