"""Render the calibrated front fisheye at the exact Marvin KVDB observation ticks."""
from pathlib import Path
import subprocess
import tempfile
from time import monotonic

import cv2
import mujoco as mj
import numpy as np

from optics import Render
from rollout.review import FF, check_stream
from .kvdb import CAMERAS, FPS, sample_steps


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
    if not np.isfinite(qpos).all():
        raise ValueError(f"Nonfinite poses in {folder}")

    engine = Render(model, 2, 2, use_preferences=False)
    data = mj.MjData(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        path = Path(work) / "fisheye_1.mp4"
        command = [str(FF / "ffmpeg"), "-v", "error", "-xerror", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "640x480", "-framerate", str(FPS), "-i", "-",
                   "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                   "-c:v", "libx264", "-threads", "1", "-g", str(FPS), "-crf", "18",
                   "-preset", "veryfast", "-colorspace", "bt709", "-color_range", "tv",
                   "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
                   "-movie_timescale", "90000", str(path)]
        start = monotonic()
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            for i, q in enumerate(qpos, 1):
                data.qpos[:] = q
                mj.mj_forward(model, data)
                frame = engine.frame(data, CAMERAS["fisheye_1"])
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
