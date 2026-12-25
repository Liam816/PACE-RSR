"""Compare Embree and OptiX on identical K200 trajectory frames before encoding.

From sim run python -m photo.compare_backends --folder results/demo/157 --frames 0 mid -1
Frame numbers refer to the 30 Hz video timeline. The default samples five frames.
"""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from photo import sensors
from turn_box import vision
from turn_box.kvdb import sample_steps


def _trajectory(folder):
    trajectory = folder / "trajectory.npz"
    if trajectory.exists():
        with np.load(trajectory, allow_pickle=False) as data:
            ticks = sample_steps(data["time"])
            return ticks, data["qpos"][ticks]
    with np.load(folder / "observations.npz", allow_pickle=False) as data:
        return data["tick"], data["qpos"]


def _frames(requested, length):
    if length < 1:
        raise ValueError("Empty trajectory")
    if not requested:
        return np.linspace(0, length - 1, min(5, length), dtype=int).tolist()
    frames = []
    for part in requested:
        for token in str(part).split(","):
            frame = length // 2 if token == "mid" else int(token)
            if not -length <= frame < length:
                raise ValueError(f"Frame {token} outside trajectory of {length} frames")
            frames.append(frame % length)
    return list(dict.fromkeys(frames))


def _annotation(summary):
    face = summary.get("label_face") or summary.get("label", {}).get("face")
    if summary.get("scan"):
        from rgbd9 import labels

        index = summary["scan"]["index"]
        face = face or "+Y"
        return labels.points(index, face)[:4], labels.normal(face)
    if face:
        from turn_box import parcel

        label = parcel.label(face)
        return vision.local_quad(label), label["normal"]
    return None


def _label_mask(camera, annotation, carton, dist):
    """Project the physical paper, rejecting back faces, self-occlusion and tools."""
    mask = np.zeros(carton.shape, np.uint8)
    if annotation is None:
        return mask.astype(bool)
    quad, normal = annotation
    world = vision.world(camera.d, quad)
    normal = camera.d.body("carton").xmat.reshape(3, 3) @ normal
    front = (camera.eye - world.mean(axis=0)) @ normal
    if front <= 0:
        return mask.astype(bool)
    if camera.sensor_name == "head":
        transform = np.eye(4)
        transform[:3, :3] = camera.axes
        transform[:3, 3] = camera.eye
        uv = vision.project(transform, world)
    else:
        from photo.fisheye import project

        uv = project(world)
    cv2.fillConvexPoly(mask, np.rint(uv).astype("i"), 1)
    y, x = np.nonzero(mask)
    # A scanned panel is not perfectly planar. Reject a different face of
    # the same mesh if its first hit lies over 15 mm off the marked panel.
    plane = front + (camera.direction[y, x] @ normal) * dist[y, x]
    mask[y, x] = carton[y, x] & (np.abs(plane) <= .015)
    return mask.astype(bool)


@contextmanager
def _camera(backend, key, qpos, xml, scan):
    old = os.environ.get("PSR_BACKEND")
    os.environ["PSR_BACKEND"] = backend
    try:
        # Parse two independent models. ScanSurface prefilters its texture
        # buffers in place and sharing a model would blur the second render.
        camera = sensors.camera(key, qpos, xml, scan=scan)
    finally:
        if old is None:
            del os.environ["PSR_BACKEND"]
        else:
            os.environ["PSR_BACKEND"] = old
    try:
        yield camera
    finally:
        camera.close()


def _render(camera, frame, annotation):
    start = time.perf_counter()
    rgb, mask = camera.image(frame)
    elapsed = time.perf_counter() - start
    # Re-query range at the same read-only pose for the depth/ID comparison.
    dist, ids = camera.depth(frame)
    moving = ids >= 0
    if not np.array_equal(moving, mask) or not np.isfinite(dist[moving]).all():
        raise ValueError(f"Invalid or unstable range pass at {camera.sensor_name}/{frame}")
    carton = moving & (camera.materials[ids] == 8)
    regions = dict(moving=moving, carton=carton, robot=moving & ~carton,
                   waybill=_label_mask(camera, annotation, carton, dist))
    return rgb, dist, ids, regions, elapsed


def _benchmark(camera, frames, setup_seconds, warmup, repeat):
    """Time synchronous RGB production with no depth queries or comparisons."""
    def measure(frame):
        start = time.perf_counter()
        camera.image(frame)
        return dict(frame=frame, seconds=time.perf_counter() - start)

    cold = [measure(frames[i % len(frames)]) for i in range(warmup)]
    samples = [measure(frame) for _ in range(repeat) for frame in frames]
    seconds = np.asarray([item["seconds"] for item in samples])
    return dict(setup_seconds=setup_seconds, warmup=cold, measured=samples,
                mean_seconds=float(seconds.mean()), median_seconds=float(np.median(seconds)),
                p95_seconds=float(np.percentile(seconds, 95)), fps=float(1 / seconds.mean()))


def _error(values):
    if not values.size:
        return None
    return dict(mean=float(values.mean()), p99=float(np.percentile(values, 99)),
                maximum=float(values.max()))


def _region(a, b, name, delta):
    left, right = a[3][name], b[3][name]
    both = left & right
    union = left | right
    count = int(union.sum())
    row = dict(embree_px=int(left.sum()), optix_px=int(right.sum()),
               common_px=int(both.sum()), disagreement_px=int((left ^ right).sum()),
               iou=float(both.sum() / count) if count else None,
               abs_rgb_on_union=_error(delta[union]))
    if both.any():
        row.update(embree_mean_rgb=a[0][both].mean(axis=0).tolist(),
                   optix_mean_rgb=b[0][both].mean(axis=0).tolist(),
                   abs_rgb_on_common=_error(delta[both]),
                   abs_depth_mm=_error(1000 * np.abs(a[1][both] - b[1][both])))
    return row


def _compare(a, b):
    delta = cv2.absdiff(a[0], b[0])
    return dict(image_seconds=dict(embree=a[4], optix=b[4]), abs_rgb=_error(delta),
                pixels_over_3_levels=int((delta.max(axis=2) > 3).sum()),
                different_first_hit_px=int((a[2] != b[2]).sum()),
                regions={name: _region(a, b, name, delta) for name in a[3]})


def _summary(rows):
    def region(name):
        return [r["regions"][name] for r in rows]

    return dict(
        worst_mean_abs_rgb=max(r["abs_rgb"]["mean"] for r in rows),
        worst_moving_mean_abs_rgb=max((r["abs_rgb_on_union"]["mean"] for r in region("moving")
                                      if r["abs_rgb_on_union"]), default=None),
        worst_moving_p99_depth_mm=max((r["abs_depth_mm"]["p99"] for r in region("moving")
                                       if r["common_px"]), default=None),
        minimum_iou={name: min((r["iou"] for r in region(name) if r["iou"] is not None), default=None)
                     for name in rows[0]["regions"]},
        common_waybill_frames=[r["frame"] for r in rows if r["regions"]["waybill"]["common_px"]],
    )


def compare(folder, frames=None, keys=None, *, benchmark=False, warmup=2, repeat=3):
    if repeat < 1 or warmup < 1:
        raise ValueError("Warmup and repeat counts must be positive")
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    ticks, qpos = _trajectory(folder)
    indices = _frames(frames, len(qpos))
    annotation = _annotation(summary)
    results = {}
    for key in keys or sensors.CAMERAS:
        with ExitStack() as stack:
            cams, times = [], {}
            for name in ("embree", "optix"):
                start = time.perf_counter()
                cams.append(stack.enter_context(_camera(name, key, qpos, folder / "scene.xml",
                                                        bool(summary.get("scan")))))
                if benchmark:
                    setup = time.perf_counter() - start
                    times[name] = _benchmark(cams[-1], indices, setup, warmup, repeat)
            rows = []
            for frame in indices:
                stats = _compare(*[_render(cam, frame, annotation) for cam in cams])
                rows.append(dict(frame=frame, tick=int(ticks[frame]), **stats))
            results[key] = dict(summary=_summary(rows), frames=rows)
            if benchmark:
                times["image_speedup"] = times["optix"]["fps"] / times["embree"]["fps"]
                results[key]["benchmark"] = times
        del cams
    return dict(folder=str(folder), trajectory_frames=len(qpos), annotated=annotation is not None,
                label_face=summary.get("label_face"), cameras=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--frames", nargs="+", help="30 Hz indices, including mid and negative indices")
    parser.add_argument("--cameras", nargs="+", choices=sensors.CAMERAS)
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    parser.add_argument("--benchmark", action="store_true",
                        help="Time image production separately from the alignment checks")
    parser.add_argument("--warmup", type=int, default=2, help="Warm-up images per backend")
    parser.add_argument("--repeat", type=int, default=3, help="Repetitions of the frame sequence")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = compare(args.folder, args.frames, args.cameras, benchmark=args.benchmark,
                     warmup=args.warmup, repeat=args.repeat)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
