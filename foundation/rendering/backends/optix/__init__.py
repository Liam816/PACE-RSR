"""Optional Linux OptiX plugin. Importing the module never touches CUDA."""

import ctypes as C
import hashlib
from pathlib import Path
import sys
import weakref


def _library(directory):
    if sys.platform != "linux":
        raise RuntimeError("The OptiX backend is supported on Linux")
    directory = Path(directory).resolve()
    library = directory / "psr_optix.so"
    program = directory / "psr_optix.ptx"
    if not (library.is_file() and program.is_file()):
        raise RuntimeError(f"Missing OptiX artifacts in {directory}. Run the OptiX build.sh first.")
    try:
        lib = C.CDLL(str(library))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {library}: {exc}") from exc
    ptx = program.read_bytes()
    digest = getattr(lib, "psr_program_hash", None)
    if digest is None:
        raise RuntimeError(f"Outdated {library}. Rebuild the OptiX backend.")
    digest.argtypes, digest.restype = [], C.c_char_p
    if digest() != hashlib.sha256(ptx).hexdigest().encode("ascii"):
        raise RuntimeError(f"Mismatched {library} and {program}. Rebuild and restart the worker.")
    ptr, i = C.c_void_p, C.c_int
    array = C.POINTER(ptr)
    lib.psr_error.argtypes, lib.psr_error.restype = [], C.c_char_p

    def checked(result, fn, args):
        if result:
            raise RuntimeError(f"{fn.__name__}: {lib.psr_error().decode(errors='replace')}")

    for name, args in (
        ("create", [i, C.c_char_p, C.c_size_t, C.POINTER(ptr)]),
        ("destroy", [ptr]),
        ("start", [ptr, ptr]),
        ("add", [ptr, array, C.POINTER(i)]),
        ("refit", [ptr, i]),
        ("depth", [ptr, array, i, i]),
        ("shade", [ptr, array]),
        ("paint", [ptr, array, i, i, C.c_float, i, i, i]),
    ):
        func = getattr(lib, "psr_" + name)
        func.argtypes, func.restype, func.errcheck = args, i, checked
    lib.psr_materials.argtypes, lib.psr_materials.restype = [], i
    return lib, ptx


def _require(a, shape, dtype="float32", write=False):
    if (a is None or a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous
            or (write and not a.flags.writeable)):
        raise ValueError(f"Expected {'writable ' if write else ''}{dtype} array {shape}")


def _pointers(*arrays):
    return (C.c_void_p * len(arrays))(*(None if a is None else a.ctypes.data for a in arrays))


class OptixSession:
    """One camera session per worker. Use the CUDA ordinal within CUDA_VISIBLE_DEVICES."""

    def __init__(self, library_dir, device, wrist):
        if type(device) is not int or not 0 <= device < 2**31:
            raise ValueError("Select an integer CUDA device ordinal")
        self._lib, program = _library(library_dir)
        self._handle = C.c_void_p()
        self._lib.psr_create(device, program, len(program), C.byref(self._handle))
        self._close = weakref.finalize(self, self._lib.psr_destroy, self._handle)
        self._parts = []
        self._resident = {}
        self._started = self._uploaded = False
        self._size = None
        self._wrist = wrist

    def _ensure_open(self):
        if not self._close.alive:
            raise RuntimeError("OptiX session is closed")

    def start(self, hdr):
        self._ensure_open()
        if self._started:
            raise RuntimeError("OptiX session already started")
        if hdr is not None:
            _require(hdr, (1024, 2048, 3))
        self._lib.psr_start(self._handle, hdr.ctypes.data if hdr is not None else None)
        self._started = True

    def add(self, v, n, uv, vi, ni, ti, mat, tex, kind):
        self._ensure_open()
        if not self._started or self._uploaded:
            raise RuntimeError("Add meshes between start() and the first frame")
        if kind not in (-1, 0, 1) or len(tex) != 3 or not len(vi):
            raise ValueError("Invalid geometry, texture slots or motion class")
        _require(mat, (6,))
        for slot, (data, indices) in enumerate(((v, vi), (n, ni), (uv, ti))):
            if slot == 2 and data is None and indices is None:
                continue
            if data is None or indices is None:
                raise ValueError("Missing mesh data or indices")
            _require(data, (len(data), 3))
            _require(indices, (len(vi), 3), "int32")
            if indices.min() < 0 or indices.max() >= len(data):
                raise ValueError("Invalid mesh attribute index")
        h, w = next((a.shape[:2] for a in tex if a is not None), (0, 0))
        for a in tex:
            if a is not None:
                _require(a, (h, w, 3), "uint8")
        # The scene may prefilter a texture in-place after constructing Studio.
        # Retain the buffers until first use, and keep skin views alive for refits.
        sizes = (C.c_int * 7)(len(v), len(n), 0 if uv is None else len(uv), len(vi), w, h, kind)
        self._parts.append(((v, n, uv, vi, ni, ti, mat, *tex), sizes))

    def refit_skin(self, index):
        self._ensure_open()
        if not 0 <= index < len(self._parts) or self._parts[index][1][-1] != -1:
            raise ValueError("Invalid skin index")
        if self._uploaded:
            self._lib.psr_refit(self._handle, index)

    def _sync(self, poses):
        self._ensure_open()
        if not self._started:
            raise RuntimeError("Call start() before rendering")
        _require(poses, (len(self._parts), 3, 4))
        if not self._uploaded:
            try:
                for arrays, sizes in self._parts:
                    self._lib.psr_add(self._handle, _pointers(*arrays), sizes)
                self._uploaded = True
            except Exception:
                self.close()
                raise

    def _calibration(self, name, array):
        # A read-only view is immutable for the duration of its use. Keep no
        # strong reference to caller arrays. Recycled addresses cannot hit.
        prev = self._resident.pop(name, None)
        if array.flags.writeable:
            return array
        key = (array.ctypes.data, array.shape)
        self._resident[name] = (weakref.ref(array), key)
        return None if prev and prev[0]() is array and prev[1] == key else array

    def depth(self, poses, eye, direction, dist, idx):
        self._sync(poses)
        h, w = dist.shape
        if min(h, w) < 1 or h * w > 2**29:
            raise ValueError("Invalid frame dimensions")
        _require(eye, (3,))
        _require(direction, (h, w, 3))
        _require(dist, (h, w), write=True)
        _require(idx, (h, w), "int32", write=True)
        self._size = None
        try:
            dirs = self._calibration("directions", direction)
            self._lib.psr_depth(self._handle, _pointers(poses, eye, dirs, dist, idx), w, h)
        except BaseException:
            self._resident.clear()
            raise
        self._size = (h, w)

    def shade(self, inputs, half=None):
        self._ensure_open()
        if not self._size:
            raise RuntimeError("Shading requires depth()")
        if not self._lib.psr_materials():
            raise RuntimeError("Rebuild OptiX with the scene material directory")
        h, w = self._size
        eye, dirs, sub, active, mat, box, table, plate, image, delta, shadow = inputs
        _require(eye, (3,))
        _require(dirs, (h, w, 3))
        _require(sub, (h, w, 4, 3))
        _require(active, (h, w), "uint8")
        _require(mat, (len(mat),), "int32")
        if len(mat) < len(self._parts):
            raise ValueError("Missing per-instance material tags")
        _require(box, (4, 3))
        _require(table, (h, w, 2))
        _require(plate, (h, w, 3))
        _require(image, (h, w, 4), write=True)
        _require(delta, (h, w, 3), write=True)
        _require(shadow, (h, w), write=True)
        if half is not None:
            _require(half, (3,))
        try:
            args = _pointers(eye, self._calibration("directions", dirs),
                             self._calibration("subpixels", sub), active, mat, box,
                             self._calibration("table", table), self._calibration("plate", plate),
                             image, delta, shadow, half)
            self._lib.psr_shade(self._handle, args)
        except BaseException:
            self._resident.clear()
            raise

    def paint(self, poses, sensor, focal, samples, rays, rgb, directions, cache_index):
        self._sync(poses)
        self._size = None
        _require(sensor, (4, 3))
        h, w, _ = rgb.shape
        _require(rgb, (h, w, 3), "uint8", write=True)
        if (min(w, h, samples, rays) < 1 or samples * rays >= 2**31
                or w * h * max(3, samples) >= 2**31):
            raise ValueError("Invalid preview dimensions or sample count")
        if directions is not None:
            _require(directions, (h, w, samples, 3))
        self._resident.pop("directions", None)
        self._lib.psr_paint(self._handle, _pointers(poses, sensor, directions, rgb),
                            w, h, focal, samples, rays, self._wrist and cache_index == -2)

    def close(self):
        self._close()
        self._parts.clear()
        self._resident.clear()


def create_session(*, library_dir, device=0, wrist=False):
    return OptixSession(library_dir, device, wrist)


def probe(library_dir, device=0):
    """Compile and link PTX against the actual selected device and driver."""
    session = create_session(library_dir=library_dir, device=device)
    session.close()
    return True
