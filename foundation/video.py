"""Shared H.264 policy for FFmpeg RGB24 streams. No CUDA import in Python."""

import os
import subprocess
from functools import lru_cache


def encoder_signature(*, threads=3):
    """Freeze portable encoding settings. Device assignment may change on resume."""
    name = os.environ.get("PSR_ENCODER", "x264")
    if name not in ("x264", "nvenc"):
        raise ValueError("PSR_ENCODER must be x264 or nvenc")
    try:
        count = int(os.environ.get("PSR_ENCODER_THREADS", threads))
    except ValueError as exc:
        raise ValueError("PSR_ENCODER_THREADS must be an integer") from exc
    if not 1 <= count <= 256:
        raise ValueError("PSR_ENCODER_THREADS must be within 1..256")
    return {"version": 1, "encoder": name, "threads": count}


def _ordinal():
    # FFmpeg uses CUDA ordinals in the inherited CUDA_VISIBLE_DEVICES namespace.
    allowed = os.environ.get("PSR_DEVICES")
    selected = os.environ.get("PSR_DEVICE")
    devices = [int(i) for i in allowed.split(",")] if allowed else []
    device = int(selected) if selected is not None else (devices or [0])[0]
    if device < 0 or (devices and device not in devices):
        raise ValueError("PSR_DEVICE must be an allowed nonnegative CUDA ordinal")
    return device


def probe_nvenc(ffmpeg, device):
    """Validate a logical device already selected by the caller or scheduler."""
    if type(device) is not int or not 0 <= device < 2**31:
        raise ValueError("NVENC requires a nonnegative CUDA ordinal")
    _check_nvenc(str(ffmpeg), str(device), os.environ.get("CUDA_VISIBLE_DEVICES"))


def _hardware_options(device, quality):
    return ["-c:v", "h264_nvenc", "-gpu", str(device), "-preset", "p4",
            "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]


@lru_cache(maxsize=32)
def _check_nvenc(ffmpeg, device, visibility):
    """Exercise both the FFmpeg build and the selected driver before rendering."""
    # An advertised encoder may still fail e.g. when libnvidia-encode is absent
    # in a compute-only container. Cache only successful probes in each worker.
    command = [
        ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", "640x480", "-r", "30", "-i", "-", "-frames:v", "1",
        *_hardware_options(device, 18), "-threads", "1", "-filter_threads", "1", "-f", "null", "-",
    ]
    message = f"PSR_ENCODER=nvenc needs FFmpeg h264_nvenc on logical CUDA device {device}"
    try:
        probe = subprocess.run(
            command, input=bytes(640 * 480 * 3 // 2), capture_output=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{message}. Failed to run {ffmpeg}: {exc}") from exc
    if probe.returncode:
        error = probe.stderr.decode(errors="replace").strip()[-700:]
        raise RuntimeError(f"{message}. Probe failed with {ffmpeg}: {error}")


def encoder_args(ffmpeg="ffmpeg", *, crf, threads, preset="fast"):
    """Build output options. NVENC uses VBR constant quality, independent of CRF."""
    settings = encoder_signature(threads=threads)
    count = str(settings["threads"])
    # Bound libavfilter as well. Otherwise a single scale filter can allocate
    # a thread for every visible logical CPU in every simultaneous process.
    common = ["-threads", count, "-filter_threads", count]
    if settings["encoder"] == "x264":
        return ["-c:v", "libx264", *common, "-crf", str(crf), "-preset", preset]
    device = _ordinal()
    probe_nvenc(ffmpeg, device)
    return [*_hardware_options(device, crf), *common]


def video(path, w=640, h=480, fps=25):
    """Return an encoder process. Write to stdin, close it, then check wait()."""
    return subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an',
        '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
        *encoder_args(crf=15, threads=3),
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-movflags', '+faststart', str(path)
    ], stdin=subprocess.PIPE)
