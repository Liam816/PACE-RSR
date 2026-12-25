"""Embree C ABI. No native handles or Embree types escape the session."""
import ctypes as C

from foundation.runtime import native_library

V, I, F = C.c_void_p, C.c_int, C.c_float


def ptr(a):
    return V(a.ctypes.data) if a is not None else None


class EmbreeSession:
    def __init__(self, directory, wrist):
        path = native_library(directory, 'camera-wrist' if wrist else 'camera')
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Run foundation/rendering/compile.sh.')
        lib = self._lib = C.CDLL(str(path))
        for fn, args, result in [
            (lib.startScene,[V],V),
            (lib.add,[V,V,V,V,I,V,V,V,I,V,V,V,V,I,I,I],None),
            (lib.refitSkin,[V,I],None),
            (lib.paintRays,[V,I,I,V,F,I,I,V,V,V,I],None),
            (lib.endScene,[V],None),
        ]:
            fn.argtypes,fn.restype=args,result
        self._scene = None
        self._passes = {}

    def bind_pass(self, name, path, symbol, arity):
        fn = getattr(C.CDLL(str(path)), symbol)
        fn.argtypes, fn.restype = [V] * (1 + arity), None
        self._passes[name] = fn

    def start(self, hdr):
        if self._scene:
            raise RuntimeError('Embree session already initialized')
        self._scene = self._lib.startScene(ptr(hdr))
        if not self._scene:
            raise RuntimeError('Cannot initialize Embree')

    def close(self):
        if self._scene:
            self._lib.endScene(self._scene)
            self._scene = None

    def add(self, v, n, uv, vi, ni, ti, mat, tex, kind):
        h, w = next((t.shape[:2] for t in tex if t is not None), (0, 0))
        self._lib.add(self._scene, ptr(v), ptr(n), ptr(uv), len(v), ptr(vi), ptr(ni),
                      ptr(ti), len(vi), ptr(mat), *(ptr(t) for t in tex), w, h, kind)

    def refit_skin(self, index):
        self._lib.refitSkin(self._scene, index)

    def paint(self, poses, sensor, focal, samples, rays, rgb, directions, cache_index):
        h, w = rgb.shape[:2]
        self._lib.paintRays(self._scene, w, h, ptr(sensor), focal, samples, rays,
                            ptr(poses), ptr(rgb), ptr(directions), cache_index)

    def depth(self, poses, eye, direction, dist, idx):
        self._passes['depth'](self._scene, *map(ptr, (poses, eye, direction, dist, idx)))

    def shade(self, inputs, half=None):
        if half is None:
            self._passes['shade'](self._scene, *map(ptr, inputs))
        else:
            self._passes['scan'](self._scene, *map(ptr, inputs), ptr(half))


def create_session(*, library_dir, device, wrist):
    return EmbreeSession(library_dir, wrist)
