"""Render the calibrated front fisheye at the exact Marvin KVDB observation ticks."""
import json
from pathlib import Path
import subprocess
import tempfile
from time import monotonic

import cv2
import mujoco as mj
import numpy as np

from foundation.video import encoder_args
from photo import sensors
from photo.engine import sha
from rollout.review import FF, check_stream
from .kvdb import FPS, sample_steps


def render_fisheye(folder, dest):
    """Write one clean H.264 sensor stream, publishing only after timestamp checks."""
    folder, dest = Path(folder), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    with np.load(folder / "trajectory.npz", allow_pickle=False) as src:
        times = src["time"]
        ticks = sample_steps(times)
        states = src["qpos"]
        if states.shape != (len(times), model.nq):
            raise ValueError(f"Unmatched poses in {folder}")
        qpos = states[ticks]
        del states
    render_poses(model, qpos, dest)
    hashes = {name: sha(folder/name) for name in ('scene.xml', 'trajectory.npz')}
    hashes[dest.name] = sha(dest)
    dest.with_suffix('.json').write_text(json.dumps(dict(frames=len(ticks), sha256=hashes,
        alignment=sensors.signature('fisheye_1', sensors.is_scan(model))),
                                                   indent=2)+'\n')
    return dest


def render_poses(model, qpos, dest):
    """Render already-sampled poses on the caller's 30 Hz image clock."""
    dest = Path(dest)
    folder = dest.parent
    if dest.exists():
        raise FileExistsError(dest)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or not len(qpos) or not np.isfinite(qpos).all():
        raise ValueError(f"Invalid poses in {folder}")
    cv2.setNumThreads(1)

    engine = sensors.camera('fisheye_1', qpos, model, scan=sensors.is_scan(model))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with engine, tempfile.TemporaryDirectory(dir=dest.parent) as work:
        path = Path(work) / "fisheye_1.mp4"
        command = [str(FF / "ffmpeg"), "-v", "error", "-xerror", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "640x480", "-framerate", str(FPS), "-i", "-",
                   "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                   *encoder_args(FF / "ffmpeg", crf=18, threads=1, preset="veryfast"),
                   "-g", str(FPS), "-colorspace", "bt709", "-color_range", "tv",
                   "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
                   "-movie_timescale", "90000", str(path)]
        start = monotonic()
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            for i in range(1, len(qpos)+1):
                frame, _ = engine.image(i-1)
                enc.stdin.write(frame.tobytes())
                if i % 300 == 0 or i == len(qpos):
                    print(f"{folder.name} fisheye {i}/{len(qpos)}  {monotonic()-start:.1f} s",
                          flush=True)
        if enc.returncode:
            raise subprocess.CalledProcessError(enc.returncode, command)
        check_stream(path, (640, 480), len(qpos))
        dest.hardlink_to(path)
    return dest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    render_fisheye(args.folder, args.dest)
