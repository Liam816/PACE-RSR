"""Bounded process dispatch for ordered episode results on CPU or CUDA."""

import json
import multiprocessing
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

from .devices import reservation
from .resources import HostMonitor, logical_cpus

_CPU_ONLY = {"PSR_BACKEND": "embree", "PSR_ENCODER": "x264", "CUDA_VISIBLE_DEVICES": ""}


@contextmanager
def _environment(values):
    original = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, prior in original.items():
            if prior is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior


def cpu_environment():
    """Keep setup and calibration subprocesses off reserved graphics devices."""
    return _environment(_CPU_ONLY)


def _worker_environment(count, gpu, cpus):
    # spawn imports the application before its initializer. Limit nested pools
    # here so e.g. scipy doesn't create N BLAS threads in every worker.
    values = dict.fromkeys(
        (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OPENCV_FOR_THREADS_NUM",
            "OPENCV_FFMPEG_THREADS",
        ),
        "1",
    )
    if gpu:
        # Embree can be paired with hardware encoding on the reserved device.
        default = "embree" if os.environ.get("PSR_ENCODER") == "nvenc" else "optix"
        values["PSR_BACKEND"] = os.environ.get("PSR_BACKEND", default)
    else:
        values.update(_CPU_ONLY)
    requested = int(os.environ.get("PSR_RENDER_THREADS", "8"))
    if not 1 <= requested <= 256:
        raise ValueError("PSR_RENDER_THREADS must be within 1..256")
    # Leave headroom for encoding in each camera process.
    values["PSR_RENDER_THREADS"] = str(max(1, min(requested, cpus // count - 1)))
    return _environment(values)


def _start(devices):
    if devices is None:
        os.environ.pop("PSR_DEVICE", None)
    else:
        os.environ["PSR_DEVICE"] = str(devices.get())


def _run(fn, item):
    # A package launched with python -m may first import cv2 when unpickling
    # the job, after the process initializer has already run.
    if "cv2" in sys.modules:
        sys.modules["cv2"].setNumThreads(1)
    start = monotonic()
    value = fn(item)
    return value, {
        "pid": os.getpid(),
        "device": os.environ.get("PSR_DEVICE"),
        "seconds": round(monotonic() - start, 3),
    }


def _write(journal, stage, event, **fields):
    if journal is None:
        return
    record = {"time": datetime.now().astimezone().isoformat(), "stage": stage, "event": event, **fields}
    with Path(journal).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def _dispatch(pool, fn, items, count, stage, journal, retries, monitor):
    pending = deque((i, 0) for i in range(len(items)))
    running = {}
    values = [None] * len(items)
    paused = False
    next_log = 0
    while pending or running:
        stop, metrics = monitor.sample()
        if stop != paused or monotonic() >= next_log:
            _write(
                journal,
                stage,
                "load",
                **metrics,
                paused=stop,
                running=len(running),
                pending=len(pending),
            )
            next_log = monotonic() + 10
        if stop != paused:
            print(f"{stage}: {'pausing new tasks' if stop else 'resuming'} {metrics}", flush=True)
            paused = stop
        if not stop:
            while pending and len(running) < count:
                i, attempt = pending.popleft()
                try:
                    future = pool.submit(_run, fn, items[i])
                except (RuntimeError, OSError) as exc:
                    _write(journal, stage, "failed", index=i, attempt=attempt, error=str(exc)[:400])
                    raise
                running[future] = i, attempt
                if monitor.cpu is not None or monitor.memory is not None:
                    # Give the OS a chance to report the footprint of newly
                    # started processes before filling the entire pool.
                    break
        if not running:
            sleep(1)
            continue
        completed, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
        for future in completed:
            i, attempt = running.pop(future)
            try:
                values[i], task = future.result()
            except Exception as exc:
                retry = attempt < retries and isinstance(exc, (OSError, subprocess.SubprocessError))
                _write(
                    journal,
                    stage,
                    "retry" if retry else "failed",
                    index=i,
                    attempt=attempt,
                    error=str(exc)[:400],
                )
                if not retry:
                    for other in running:
                        other.cancel()
                    raise
                pending.append((i, attempt + 1))
            else:
                _write(journal, stage, "finished", index=i, attempt=attempt, **task)
    return values


def run_tasks(fn, items, *, workers, stage, devices=(), journal=None, retries=0):
    """Run picklable jobs, one in flight per worker, keeping the original order.

    A non-empty list of logical CUDA ordinals binds one process per selected
    device for this pool's lifetime. CPU and memory limits gate new submissions,
    not in-flight work. Only opt-in idempotent I/O jobs should request retries.
    """
    if (
        type(workers) is not int
        or workers < 1
        or type(retries) is not int
        or retries < 0
        or len(set(devices)) != len(devices)
        or any(type(i) is not int or not 0 <= i < 2**31 for i in devices)
    ):
        raise ValueError("Invalid worker count, retry count or device list")
    items = list(items)
    if not items:
        return []
    monitor = HostMonitor()
    cpus = logical_cpus(monitor.cpu)
    count = min(workers, len(items), len(devices) or cpus)
    devices = tuple(devices[:count])
    ctx = multiprocessing.get_context("spawn")
    start = monotonic()
    with _worker_environment(count, bool(devices), cpus), reservation(devices):
        _write(
            journal,
            stage,
            "start",
            workers=count,
            devices=devices,
            jobs=len(items),
            cpu_limit=monitor.cpu,
            memory_limit=monitor.memory,
            render_threads=int(os.environ["PSR_RENDER_THREADS"]),
        )
        bindings = ctx.SimpleQueue() if devices else None
        try:
            for device in devices:
                bindings.put(device)
            with ProcessPoolExecutor(
                count, mp_context=ctx, initializer=_start, initargs=(bindings,)
            ) as pool:
                values = _dispatch(pool, fn, items, count, stage, journal, retries, monitor)
        finally:
            if bindings is not None:
                bindings.close()
    _write(journal, stage, "done", seconds=round(monotonic() - start, 3))
    return values
