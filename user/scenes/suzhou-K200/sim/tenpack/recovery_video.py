"""Render saved K200 scans and compare three suction recoveries on a single 30 Hz clock.

From sim/, use --folder results/NAME --slots 157 125 23 for directories 157, 125
and 23 in that row order. One directory number renders just that camera pair.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from functools import lru_cache
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw

from photo import sensors
from photo.engine import sha
from rgbd9 import dataset, labels, render
from rgbd9.mosaic import BOXES
from turn_box import dynamics, kvdb, kvdb_dataset, kvdb_fisheye
from turn_box.batch import save
from turn_box.mosaic import FF, FPS, TW, TH, label, clock, count_frames, luma, read
from .grid import W, H, TOP, BAND, INK, SLATE, MINT, MUTED, action


MODES = {
    "partial": ("部分吸附", MINT),
    "regrip": ("中途脱吸重贴", "#ffbf77"),
    "retry": ("多次试探", "#9ec8ff"),
    "baseline": ("历史对照", MUTED),
}


@dataclass
class Trial:
    folder: Path
    row: dict
    ticks: np.ndarray
    valves: np.ndarray
    seals: np.ndarray
    mode: str


def pair(folder):
    """Use the scan identity in summary.json, independent of the batch numbering."""
    start = monotonic()
    cv2.setNumThreads(1)
    with (folder / ".camera.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        row = dataset.load(folder / "summary.json")
        i = row["scan"]["index"]
        if (
            not row["success"]
            or row["task"] != "dual_arm_turn_and_center"
            or not 1 <= i <= len(BOXES)
            or row["scan"]["id"] != BOXES[i - 1][0]
            or row.get("unexpected")
            or not all(row["checks"].values())
        ):
            raise ValueError(f"Expected an accepted scan in {folder}")
        dynamics.verify(folder, row)
        ev = row["events"]
        mode = (ev.get("suction_recovery") or {}).get("mode", "baseline")
        if mode not in MODES:
            raise ValueError(f"Unrecognized suction recovery in {folder}: {mode}")
        for key in ("trajectory.npz", "scene.xml"):
            if sha(folder / key) != row["sha256"][key]:
                raise ValueError(f"Changed source {folder / key}")
        if mode != "baseline":
            from . import report

            report.verify(folder)
            dataset.verified_recovery(folder, row)
        # Check any existing camera before starting a potentially long render.
        paths = kvdb_dataset.prepare_cameras(folder, False)
        if not (folder / "label.json").exists():
            labels.verify(i, folder=folder)
        if not labels.verified(dataset.load(folder / "label.json"), row):
            raise ValueError(f"Invalid simulated label at {folder}")
        new_head = not paths["top"].exists()
        if new_head:
            render.render(folder)
        if new_head or not (folder / "label-video.json").exists():
            labels.verify(i, folder=folder, video=True)
        if not labels.verified(dataset.load(folder / "label-video.json"), row, video=True):
            raise ValueError(f"Invalid recorded label at {folder}")
        if not paths["fisheye_1"].exists():
            kvdb_fisheye.render_fisheye(folder, paths["fisheye_1"])
        kvdb_dataset.prepare_cameras(folder, False)
        head = dataset.load(folder / "video.json")
        fish = dataset.load(folder / "fisheye_1.json")
        if sha(folder / "observations.npz") != head["sha256"]["observations.npz"]:
            raise ValueError(f"Changed observations at {folder}")
        with (
            np.load(folder / "trajectory.npz", allow_pickle=False) as src,
            np.load(folder / "observations.npz", allow_pickle=False) as obs,
        ):
            ticks = kvdb.sample_steps(src["time"])
            np.testing.assert_array_equal(ticks, obs["tick"])
            np.testing.assert_array_equal(np.arange(len(ticks)) / FPS, obs["pts"])
            for key in ("sealed", "valves", "qpos"):
                np.testing.assert_array_equal(src[key][ticks], obs[key])
            seals = obs["sealed"][:, 1].sum(axis=1)
            valves = obs["valves"][:, 1]
        if (
            head["scan"]["id"] != row["scan"]["id"]
            or head["frames"] != len(ticks)
            or fish["frames"] != len(ticks)
            or any(count_frames(p, (TW, TH)) != len(ticks) for p in paths.values())
        ):
            raise ValueError(f"Camera timing mismatch in {folder}")
        print(
            f"{folder.name} {mode}: verified {len(ticks)} pairs in {monotonic() - start:.1f}s",
            flush=True,
        )
        return Trial(folder, row, ticks, valves, seals, mode)


def stage(ev, tick, seals):
    """Show only events already observed by this frame, including failed probes."""
    recovery = ev.get("suction_recovery") or {}
    detected = recovery.get("detected_i")
    if detected is None or tick < ev["pull_i"] or tick >= ev["off_i"]:
        return action(ev, tick)
    if tick < detected:
        if seals == 0:
            return "脱吸 · 末端继续运动"
        return "部分吸附 · 拖动" if seals < 12 else action(ev, tick)
    if recovery["mode"] == "partial":
        return "转角不足 · 减速"
    title = "调整吸附位置"
    for j, probe in enumerate(recovery.get("probes", ()), 1):
        if tick < probe["start_i"]:
            break
        if tick < probe["end_i"]:
            return f"第 {j} 次试拉"
        title = "恢复吸拖" if probe["followed"] else "跟随不足 · 再贴合"
    return title


@lru_cache(256)
def caption(mode, slot, name, mass, title, valve, seals):
    desc, color = MODES[mode]
    band = Image.new("RGB", (W, BAND), SLATE)
    d = ImageDraw.Draw(band)
    label(d, 22, 23, desc, 22, 620, color)
    label(d, 186, 24, f"#{slot:03d}", 18, 570, MUTED, latin=True)
    label(d, 256, 23, name, 20, 590)
    label(d, 616, 24, f"{mass:.2f} kg", 18, 540, MUTED, "rm", True)
    label(d, 664, 23, title, 20, 570)
    label(d, 918, 23, "右阀开" if valve else "右阀关", 18, 540, MINT if valve else MUTED)
    label(d, 1006, 23, f"密封 {seals} / 14", 18, 540, color if seals else MUTED)
    return band


def strips(trials):
    """Keep all titles and telemetry outside the unscaled camera images."""
    base = Image.new("RGB", (W, TOP + 3 * BAND), INK)
    d = ImageDraw.Draw(base)
    label(d, 22, 32, "K200", 29, 660, latin=True)
    label(d, 135, 31, "头部主相机", 24, 610)
    label(d, 616, 32, "HEAD", 17, 600, MUTED, "rm", True)
    label(d, 664, 31, "前鱼眼相机", 24, 610)
    label(d, 1256, 32, "FISHEYE  01", 17, 600, MUTED, "rm", True)
    for frame in range(max(len(t.ticks) for t in trials)):
        for j, t in enumerate(trials):
            n = len(t.ticks)
            k = min(frame, n - 1)
            row, y = t.row, TOP + j * BAND
            title = stage(row["events"], t.ticks[k], t.seals[k]) if frame < n else "已完成 · 末帧保持"
            band = caption(
                t.mode,
                row.get("slot", int(t.folder.name)),
                BOXES[row["scan"]["index"] - 1][1],
                row["mass_kg"],
                title,
                bool(t.valves[k]),
                int(t.seals[k]),
            )
            base.paste(band, (0, y))
            label(d, W - 24, y + 24, clock(k), 19, 520, MUTED, "rm", True)
            d.rectangle(
                (0, y + BAND - 3, round((W - 1) * (k + 1) / n), y + BAND - 1), fill=MODES[t.mode][1]
            )
        yield base.tobytes()


def encode(path, trials, sources, length):
    cmd = [str(FF / "ffmpeg"), "-v", "error", "-xerror", "-y"]
    graph = []
    for j, (source, n) in enumerate(sources):
        cmd.extend(["-threads", "1", "-i", str(source)])
        graph.append(f"[{j}:v]tpad=stop_mode=clone:stop={length - n}[c{j}]")
    cmd += [
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{TOP + 3 * BAND}",
        "-pix_fmt",
        "rgb24",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    graph += [
        "[6:v]scale=out_range=tv:out_color_matrix=bt709,format=yuv420p,split=4[a][b0][b1][b2]",
        f"[a]crop={W}:{TOP}:0:0[top]",
    ]
    for j in range(3):
        graph += [
            f"[b{j}]crop={W}:{BAND}:0:{TOP + j * BAND}[bar{j}]",
            f"[c{2 * j}][c{2 * j + 1}]hstack=inputs=2:shortest=1[row{j}]",
        ]
    graph.append("[top][bar0][row0][bar1][row1][bar2][row2]vstack=inputs=7:shortest=1[out]")
    cmd += [
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[out]",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-g",
        "60",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        "-movie_timescale",
        "90000",
        "-fps_mode",
        "passthrough",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for data in strips(trials):
            encoder.stdin.write(data)
    if encoder.returncode or count_frames(path, (W, H)) != length:
        raise ValueError("Review encoding failed")


def verify(path, sources, length):
    """Check every encoded image against its camera, including the held tail."""
    peaks = np.zeros(6)
    last = [None] * 6
    with ExitStack() as stack:
        streams = [stack.enter_context(luma(p)) for p, _ in sources]
        video = stack.enter_context(luma(path))
        for k in range(length):
            frame = read(video, W, H)
            for j, stream in enumerate(streams):
                if k < sources[j][1]:
                    last[j] = read(stream, TW, TH)
                y, x = TOP + BAND + j // 2 * (TH + BAND), j % 2 * TW
                error = cv2.norm(frame[y : y + TH, x : x + TW], last[j], cv2.NORM_L1) / (TW * TH)
                if error > 4:
                    raise ValueError(f"Mismatched {sources[j][0]} at frame {k}: {error:.3f}")
                peaks[j] = max(peaks[j], error)
    return peaks.tolist()


def compose(root, trials):
    if [t.mode for t in trials] != ["partial", "regrip", "retry"]:
        raise ValueError("Expected partial, regrip, retry in row order")
    sources = [
        (t.folder / name, len(t.ticks)) for t in trials for name in ("head.mp4", "fisheye_1.mp4")
    ]
    length = max(n for _, n in sources)
    path = root / "K200-recovery-3x2.mp4"
    tmp = path.with_suffix(".tmp.mp4")
    encode(tmp, trials, sources, length)
    errors = verify(tmp, sources, length)
    tmp.replace(path)
    save(
        root / "recovery-grid.json",
        dict(
            fps=FPS,
            size=[W, H],
            frames=length,
            cameras=["head", "fisheye_1"],
            alignment=sensors.alignment(),
            sha256=sha(path),
            max_frame_luma_mae=errors,
            rows=[
                dict(
                    folder=t.folder.name,
                    slot=t.row.get("slot", int(t.folder.name)),
                    mode=t.mode,
                    scan=t.row["scan"]["id"],
                    frames=len(t.ticks),
                    held_frames=length - len(t.ticks),
                    camera_sha256=[sha(t.folder / name) for name in ("head.mp4", "fisheye_1.mp4")],
                    trajectory_sha256=t.row["sha256"]["trajectory.npz"],
                )
                for t in trials
            ],
        ),
    )
    print(f"Verified all six tiles, {length} frames at {FPS} fps: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        required=True,
        help="One numeric folder for caching, or three in top-to-bottom order",
    )
    parser.add_argument("--jobs", type=int, default=3, help="Number of concurrent camera pairs")
    args = parser.parse_args()
    if len(args.slots) not in (1, 3) or len(set(args.slots)) != len(args.slots):
        parser.error("Supply one or three distinct slot numbers")
    if args.jobs < 1 or min(args.slots) < 1:
        parser.error("Expected positive --jobs and --slots")
    root = args.folder.resolve()
    folders = [root / f"{slot:02d}" for slot in args.slots]
    start = monotonic()
    if len(folders) == 1 or args.jobs == 1:
        trials = list(map(pair, folders))
    else:
        with ProcessPoolExecutor(min(args.jobs, 3)) as workers:
            trials = list(workers.map(pair, folders))
    if len(trials) == 3:
        with (root / ".recovery-grid.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            compose(root, trials)
    print(f"Finished in {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
