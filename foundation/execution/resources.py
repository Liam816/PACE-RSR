"""Soft admission limits sampled from host counters without optional packages."""

import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import sleep


def _linux():
    # Exclude guest times, already included in the first two fields.
    with Path("/proc/stat").open() as stream:
        ticks = [int(t) for t in stream.readline().split()[1:9]]
    mem = {
        key: int(value.split()[0])
        for key, value in (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    }
    memory = 1 - mem["MemAvailable"] / mem["MemTotal"]
    return sum(ticks), ticks[3] + ticks[4], memory


@lru_cache(maxsize=1)
def _host_port():
    # Reuse a single Mach send right across a long production run.
    mach = ctypes.CDLL(None)
    return mach, mach.mach_host_self()


def _darwin():
    # Mach counts are expressed in 32-bit words even for HOST_VM_INFO64.
    mach, host = _host_port()

    def stats(fn, flavor, minimum):
        words = (ctypes.c_uint32 * 64)()
        count = ctypes.c_uint32(len(words))
        if fn(host, flavor, words, ctypes.byref(count)) or count.value < minimum:
            raise RuntimeError("Could not read Mach host counters")
        return words

    tick = stats(mach.host_statistics, 3, 4)
    vm = stats(mach.host_statistics64, 4, 36)
    info = stats(mach.host_info, 1, 12)
    total = info[10] + (info[11] << 32)
    # Wired + compressor + anonymous - purgeable. Exclude reclaimable file cache.
    used = vm[3] + vm[32] + vm[35] - vm[22]
    return sum(tick[:4]), tick[2], used * os.sysconf("SC_PAGESIZE") / total


def _fraction(key):
    if key not in os.environ:
        return None
    value = float(os.environ[key])
    if not 0 < value <= 1:
        raise ValueError(f"{key} must be a fraction in (0, 1]")
    return value


def logical_cpus(limit):
    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    return max(1, int(available * (limit or 1.0)))


class HostMonitor:
    """Stop new submissions under pressure. Already running jobs still finish."""

    def __init__(self):
        self.cpu = _fraction("PSR_CPU_LIMIT")
        self.memory = _fraction("PSR_MEMORY_LIMIT")
        self.read = {"darwin": _darwin, "linux": _linux}[sys.platform]
        self.prev = self.read()
        self.busy = 0.0
        if self.cpu is not None:
            sleep(0.15)  # first CPU admission needs a non-empty time window

    def sample(self):
        total, idle, used = self.read()
        delta = total - self.prev[0]
        if delta > 0:
            self.busy = min(1.0, max(0.0, 1 - (idle - self.prev[1]) / delta))
        self.prev = total, idle, used
        pause = (self.cpu is not None and self.busy >= self.cpu) or (
            self.memory is not None and used >= self.memory
        )
        return pause, {"cpu": round(self.busy, 4), "memory": round(used, 4)}
