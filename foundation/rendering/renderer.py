"""Synchronous, windowless RGB frames from a caller-owned simulation state."""
import threading

import cv2
import numpy as np

from .lens import lens, pose
from .studio import Studio, float32


class Renderer:
    """Render named MJCF cameras, optionally with calibrated ray directions.

    For calibrated cameras, pass a mapping of camera names to lens profiles
    and optional near clip distances in metres. Other cameras use MJCF fovy.
    A custom Studio can provide the environment map and material defaults.
    Static path reuse is limited to three cameras and 2 × 2 sampling. It
    checks both the camera pose and occlusion by dynamic geometry each frame.
    """

    def __init__(self, model, *, library_dir='work', width=640, height=480,
                 samples=1, rays=1, static_cache=True, cached_cameras=None,
                 calibration=None, near=None, studio=None, backend=None, device=None):
        for value in (width, height, samples, rays):
            if type(value) is not int or value < 1:
                raise ValueError('Width, height, samples and rays must be positive integers')
        # The native shader uses signed int indices into the per-pixel buffers.
        if width * height * max(3, samples) > 2**31 - 1 or samples * rays > 2**31 - 1:
            raise ValueError('Frame or sampling counts exceed native buffer limits')
        self.m = model
        self.width, self.height = width, height
        self.samples, self.rays = samples, rays
        self.static_cache = static_cache
        self._lock = threading.Lock()
        if cached_cameras is None:
            cached_cameras = [model.cam(i).name for i in range(min(3, model.ncam))]
        self._fixed = {name: i for i, name in enumerate(cached_cameras) if i < 3} if static_cache else {}
        self._near = dict(near or {})
        self._lenses = {}
        for name, profile in (calibration or {}).items():
            if tuple(profile['resolution']) != (width, height):
                raise ValueError(f'Lens resolution mismatch for camera {name}')
            self._lenses[name] = lens(profile, samples)
        if studio is not None and studio.m is not model:
            raise ValueError('Studio was initialized with a different model')
        if studio is not None and (backend is not None or device is not None):
            raise ValueError("Choose the backend and device on the supplied Studio")
        self._owned = studio is None
        self._studio = studio if studio is not None else Studio(
            model, library_dir=library_dir, backend=backend, device=device)

    def close(self):
        if self._owned:
            with self._lock:
                self._studio.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def frame(self, data, name):
        """Return an H × W × 3 RGB uint8 array after mj_forward or mj_step."""
        if data.model is not self.m:
            raise ValueError('Camera data must belong to the renderer model')
        transform = pose(data, name)
        sensor = float32(np.column_stack((transform[:3, 3], transform[:3, :3])).T)
        directions = self._lenses.get(name)
        if directions is not None:
            # A mismatched sample count would let the native shader read
            # beyond the calibration buffer.
            if directions.shape != (self.height, self.width, self.samples, 3):
                raise ValueError('Calibration buffer no longer matches the renderer')
            focal = self._near.get(name, 0.)
        else:
            fovy = self.m.cam(name).fovy[0]
            focal = .5 * self.height / np.tan(.5 * np.deg2rad(fovy))

        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        studio = self._studio
        with self._lock:
            studio.update(data)
            studio.session.paint(studio.poses, sensor, focal, self.samples, self.rays,
                                 rgb, directions, self._fixed.get(name, -1))
        # Spatial filtering only, so frames can be replayed in arbitrary order.
        return cv2.bilateralFilter(rgb, 5, 35 if self.rays * self.samples <= 2 else 26, 1.25)
