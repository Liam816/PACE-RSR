"""Reserve explicitly requested CUDA devices without changing the caller's visibility."""

import ctypes as C
import fcntl
import os
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import UUID

from ..video import encoder_signature


def render_devices(workers=None):
    """Resolve a logical GPU whitelist. Never expand it based on machine size."""
    if workers is not None and (type(workers) is not int or workers <= 0):
        raise ValueError("Expected a positive worker count")
    backend = os.environ.get("PSR_BACKEND", "embree")
    if backend not in ("embree", "optix"):
        raise ValueError(f"Unresolved rendering backend {backend!r}")
    if encoder_signature()["encoder"] == "x264" and backend == "embree":
        return ()
    values = os.environ.get("PSR_DEVICES", "0").split(",")
    ids = tuple(int(value) for value in values)
    if min(ids) < 0 or max(ids) >= 2**31 or len(set(ids)) != len(ids):
        raise ValueError("PSR_DEVICES must list distinct nonnegative CUDA ordinals")
    return ids[:workers]


def _gpu_uuid(ordinal):
    # CUDA itself resolves CUDA_VISIBLE_DEVICES (ordinal or UUID list), device
    # order and container remapping. nvidia-smi indices need not match CUDA's.
    if type(ordinal) is not int or not 0 <= ordinal < 2**31:
        raise ValueError("Expected a nonnegative CUDA ordinal")
    cuda = C.CDLL("libcuda.so.1")
    dev = C.c_int()
    uuid = (C.c_ubyte * 16)()
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGet(C.byref(dev), ordinal)
        or cuda.cuDeviceGetUuid(C.byref(uuid), dev)
    ):
        raise RuntimeError(f"CUDA device {ordinal} is unavailable")
    return "GPU-" + str(UUID(bytes=bytes(uuid)))


def _check_idle(uuid):
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--id={uuid}", f"--query-{fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=12,
        ).strip()

    pids = query("compute-apps=pid")
    if pids or int(query("gpu=utilization.gpu")) >= 10:
        raise RuntimeError(
            f"GPU {uuid} is busy. Choose an idle device or explicitly set PSR_ALLOW_BUSY_GPU=1."
        )


@contextmanager
def reservation(devices):
    """Local cooperative locks prevent concurrent schedulers using the same GPU."""
    with ExitStack() as stack:
        for ordinal in devices:
            uuid = _gpu_uuid(ordinal)
            path = Path("/tmp") / f"psr-{uuid}.lock"
            fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            stack.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another PSR job owns {uuid}") from exc
            if os.environ.get("PSR_ALLOW_BUSY_GPU") != "1":
                _check_idle(uuid)
        yield
