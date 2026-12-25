"""Exercise all PSR_DEVICES through the production scheduler and OptiX pipeline."""

import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import zlib

from foundation.execution import render_devices, run_tasks

from . import create_session


def _render(library, device):
    import numpy as np

    from .test_optix import mesh, scene

    start = monotonic()
    session = create_session(library_dir=library, device=device)
    try:
        session.start(None)
        mesh(session, 0, .7)
        poses, eye, _, _, _ = scene(1)
        sensor = np.vstack([eye, np.diag(np.array([1, 1, -1], np.float32))])
        rgb = np.empty((72, 96, 3), np.uint8)
        ready = monotonic()

        def paint():
            session.paint(poses, sensor, 64., 1, 1, rgb, None, -1)

        paint()
        first = monotonic()
        reference = rgb.copy()
        paint()
        repeated = monotonic()
        if rgb.std() <= 1 or not np.array_equal(rgb, reference):
            raise RuntimeError(f"GPU {device} returned a blank or unstable render")
        poses[0, 0, 3] = 3.
        paint()
        changed = int(np.count_nonzero(np.any(rgb != reference, axis=2)))
        if not changed:
            raise RuntimeError(f"GPU {device} failed the transform check")
    finally:
        session.close()
    return dict(device=device, pid=os.getpid(), crc32=f"{zlib.crc32(reference):08x}",
                changed_pixels=changed, setup_seconds=ready-start, first_seconds=first-ready,
                repeat_seconds=repeated-first, total_seconds=monotonic()-start)


def _worker(job):
    library, directory, devices, deadline = job
    device = int(os.environ["PSR_DEVICE"])
    try:
        result = _render(library, device)
        # Keep this process occupied until every distinct worker has painted.
        # Otherwise a fast worker can dequeue another GPU's job during startup.
        (directory / str(device)).touch(exist_ok=False)
        while any(not (directory / str(i)).exists() for i in devices):
            if (directory / "failed").exists():
                raise RuntimeError("Another GPU failed its render check")
            if monotonic() >= deadline:
                raise TimeoutError("Some requested GPU workers did not finish")
            sleep(.05)
        return result
    except BaseException as exc:
        (directory / "failed").touch()
        print(f"GPU {device}: {exc}", file=sys.stderr, flush=True)
        raise


def _dispatch(library, directory, deadline):
    os.environ["PSR_BACKEND"] = "optix"
    devices = render_devices()
    job = (library, Path(directory), devices, float(deadline))
    start = monotonic()
    with redirect_stdout(sys.stderr):
        rows = run_tasks(_worker, [job] * len(devices), workers=len(devices),
                         devices=devices, stage="optix-smoke")
    if sorted(r["device"] for r in rows) != sorted(devices):
        raise RuntimeError("Missing or duplicate GPU results")
    rows.sort(key=lambda r: r["device"])
    print(json.dumps(dict(devices=devices, results=rows, elapsed_seconds=monotonic()-start,
                          matching_crc32=len({r["crc32"] for r in rows}) == 1), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120, help="Overall deadline in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    # A paused admission monitor or stalled native call cannot be interrupted
    # reliably by a Python worker timeout. Supervise a dedicated process group.
    with tempfile.TemporaryDirectory(prefix="psr-optix-smoke-") as directory:
        cmd = [sys.executable, "-c",
               "from foundation.rendering.backends.optix.smoke import _dispatch; "
               "import sys; _dispatch(*sys.argv[1:])",
               str(args.library_dir.resolve()), directory, str(monotonic() + args.timeout)]
        process = subprocess.Popen(cmd, start_new_session=True)
        try:
            status = process.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            # Let multiprocessing's resource tracker release named semaphores
            # before escalating if a worker is still stuck in the driver.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                sleep(.25)
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # Some hosts return EPERM for a group containing only zombies.
                if process.poll() is None:
                    raise
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            done = sorted(int(p.name) for p in Path(directory).iterdir() if p.name.isdigit())
            reason = "Interrupted" if isinstance(exc, KeyboardInterrupt) else "Timed out"
            raise SystemExit(f"{reason}. Requested GPUs {os.getenv('PSR_DEVICES', '0')}, "
                             f"completed GPUs {done}") from None
        if status:
            raise SystemExit(status)


if __name__ == "__main__":
    main()
