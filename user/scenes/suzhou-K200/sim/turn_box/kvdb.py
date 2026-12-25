"""Direct Marvin v3 export of a checked turn-box episode, one key per camera."""
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import mujoco as mj
import numpy as np

from build import AJ, D, DT, SOURCE
from photo import sensors
from .scene import MODELS

PROFILE = D.parent / "config/marvin_v3"
FPS = 30
CAMERAS = sensors.CAMERAS


def label_python():
    """Keep the optional Arrow stack separate from the locked simulator environment."""
    python = os.getenv("KV_PY")
    if python is None:
        # Desktop launches do not necessarily inherit a conda shell.
        roots = [Path(os.environ["CONDA_EXE"]).parents[1]] if os.getenv("CONDA_EXE") else []
        roots += [Path("/opt/miniconda3"), Path.home()/"miniconda3",
                  Path.home()/"miniforge3", Path.home()/"anaconda3"]
        candidates = [D.parent / ".runtime/kvdb/bin/python"]
        candidates.extend(base / "envs/quic/bin/python" for base in roots)
        python = next((str(p) for p in candidates if p.is_file()), sys.executable)
    try:
        subprocess.run([python, "-I", "-c", "import numpy, pyarrow, lz4.frame"], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Set KV_PY to a Python with numpy, pyarrow and lz4. "
                           "See docs/varied.md and config/kvdb-requirements.txt.") from exc
    return python


def sample_steps(time):
    # Use the last completed physics step, including at exact multiples of 1/30 s.
    if len(time) < 2 or time[0] != 0 or not np.allclose(np.diff(time), DT, rtol=0, atol=1e-10):
        raise ValueError("Invalid rollout time base")
    count = round(time[-1] * FPS)
    if count < 1:
        raise ValueError("Empty video")
    return np.arange(count, dtype=np.int64) * round(1 / DT) // FPS


def tcp(model, joints):
    """Map native TCP_Link poses back to the recorder's URDF Chassis_Link frame."""
    d = mj.MjData(model)
    ref = d.body("Arm_reference")
    tools = [d.body("TCP_Link_" + side) for side in "LR"]
    poses = np.empty((len(joints), 2, 9))
    for row, q in zip(poses, joints, strict=True):
        d.qpos[AJ] = q
        mj.mj_kinematics(model, d)
        inverse = ref.xmat.reshape(3, 3).T
        for arm, tool in zip(row, tools, strict=True):
            arm[:3] = inverse @ (tool.xpos - ref.xpos)
            arm[3:] = (inverse @ tool.xmat.reshape(3, 3)).T[:2].ravel()
    return poses


def telemetry(model, source, ticks, qpos):
    # Reproduce float32 radian sensor quantization before FK and degree conversion.
    state = qpos[:, AJ].astype("f4").astype("f8")
    action = source["ctrl"][ticks].astype("f4").astype("f8")
    valves = source["valves"].astype("u1")
    do = valves[ticks]  # Electrical feedback. Residual vacuum lives in the physics.
    phase = (ticks >= int(source["return_start_i"])).astype("i8")
    moving = np.r_[False, np.max(abs(np.diff(action, axis=0)), axis=1) > 1e-7]
    cycle = 1. + ticks / round(1 / DT)
    capture = 1. + np.arange(len(ticks)) / FPS
    columns = {}
    for prefix, joints in (("", state), ("act_", action)):
        columns[prefix + "joint_state"] = np.rad2deg(joints)
        poses = tcp(model, joints)
        for i, side in enumerate(("left", "right")):
            columns[prefix + side + "_pos"] = poses[:, i, :3]
            columns[prefix + side + "_rot"] = poses[:, i, 3:]
    columns.update({
        "observation.capture_time": capture,
        "observation.source_time": np.column_stack([cycle, cycle, capture]),
        "action.source_seq": ticks + 1,
        "action.source_kind": np.where(phase, 2, np.where(moving, 0, 1)).astype("i8"),
        "observation.control_phase": phase,
        "episode.success": np.ones(len(ticks), dtype="i8"),
        "observation.cycle_time": cycle,
        "observation.camera_time": np.column_stack([capture, capture]),
        "action.selected": np.ones(len(ticks), dtype=bool),
        "observation.suction": do,
        "observation.suction_valid": np.ones_like(do),
        "action.suction": do,
        "action.suction_valid": np.maximum.accumulate(valves, axis=0)[ticks],
    })
    for prefix, key in (("", "eef_state"), ("act_", "eef_action")):
        columns[prefix + "left_claw"] = do[:, 0]
        columns[prefix + "right_claw"] = do[:, 1]
        columns[key] = np.column_stack([columns[prefix + side + field]
                                       for side in ("left", "right")
                                       for field in ("_pos", "_rot", "_claw")]).astype("f4")
    if not all(np.isfinite(x).all() for x in columns.values()):
        raise ValueError("Non-finite KVDB telemetry")
    return columns


def render(model, qpos, work):
    cameras = {k:sensors.camera(k, qpos, model, scan=sensors.is_scan(model)) for k in CAMERAS}
    with ExitStack() as stack:
        writers = {}
        for key in CAMERAS:
            cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "640x480", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-threads", "1", "-crf", "18", "-preset", "veryfast",
                   "-g", str(FPS), str(work / (key + ".mp4"))]
            writers[key] = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for i in range(len(qpos)):
            for key, camera in cameras.items():
                writers[key].stdin.write(camera.image(i)[0].tobytes())
            if i % 200 == 0:
                print(f"KVDB camera pairs {i+1}/{len(qpos)}", flush=True)
    for writer in writers.values():
        if writer.returncode:
            raise subprocess.CalledProcessError(writer.returncode, writer.args)


def pack_streams(dataset, episodes):
    """Store each episode's two full-length sensor streams, in capture order."""
    with (dataset / "data.kvdb").open("xb") as out, (dataset / "data.kvdb.cache").open("x") as cache:
        for index, (paths, count) in enumerate(episodes):
            for camera in CAMERAS:
                path = paths[camera]
                probe = subprocess.check_output([
                    "ffprobe", "-v", "error", "-count_frames", "-show_entries",
                    "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames",
                    "-of", "json", str(path)])
                stream, = json.loads(probe)["streams"]
                if stream != dict(codec_name="h264", pix_fmt="yuv420p", width=640, height=480,
                                  avg_frame_rate=f"{FPS}/1", nb_read_frames=str(count)):
                    raise ValueError(f"Invalid {camera} video in {path}: {stream}")
                key = f"{camera}/{index:04d}".encode("ascii")
                size = path.stat().st_size
                out.write(struct.pack("<Q", len(key)) + key)
                # PACE seeks to the uint64 payload length, immediately before the MP4.
                cache.write(f"{key.decode()},{out.tell()},{size}\n")
                out.write(struct.pack("<Q", size))
                with path.open("rb") as video:
                    shutil.copyfileobj(video, out)


def pack(work, dataset, count):
    paths = {camera: work / (camera + ".mp4") for camera in CAMERAS}
    pack_streams(dataset, [(paths, count)])


def metadata(folder, dataset, columns):
    meta = json.loads((PROFILE / "schema.json").read_text())
    calibration = json.loads((D.parent / "data/dec23/meta/marvin.json").read_text())["camera_calibration"]
    calibration["source"] = "K200 simulation using the recorded head camera calibration"
    if meta["fps"] != FPS or calibration["fps"] != FPS:
        raise ValueError("Incompatible camera profile")
    head = MODELS["head"]
    for name, key in (("fx", "fx"), ("fy", "fy"), ("cx", "ppx"), ("cy", "ppy"), ("distortion", "coefficients")):
        np.testing.assert_allclose(head[name], calibration[key], rtol=0, atol=1e-12)
    meta.update(source_dataset=os.path.relpath(folder, D.parent), camera_calibration=calibration,
                converted_frame_count=len(columns["joint_state"]))
    model = dataset / "model"
    model.mkdir()
    for name, digest in meta["kinematics"]["model_files_sha256"].items():
        data = (SOURCE if name == "robot.urdf" else PROFILE / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Marvin capture model mismatch: {name}")
        (model / name).write_bytes(data)
    error = float(abs(columns["joint_state"] - columns["act_joint_state"]).max())
    validation = meta["validation"]
    warnings = [] if error <= validation["max_joint_error_deg"] else [f"Max joint error {error:.6f} deg"]
    validation.update(observed_max_joint_error_deg={"0": error}, joint_warnings=warnings)
    return meta


def export(folder, python):
    source = folder / "trajectory.npz"
    name = datetime.fromtimestamp(source.stat().st_mtime).strftime("marvin_%Y%m%d_%H%M%S_%f_kvdb")
    target = D / "results/kvdb" / name
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    with np.load(source, allow_pickle=False) as data:
        ticks = sample_steps(data["time"])
        qpos = data["qpos"][ticks]
        columns = telemetry(model, data, ticks, qpos)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        dataset = work / name
        dataset.mkdir()
        meta = metadata(folder, dataset, columns)
        np.savez(work / "columns.npz", **columns)
        subprocess.run([python, "-I", str(Path(__file__).with_name("kvdb_labels.py")),
                        str(work / "columns.npz"), str(dataset / "label.pkl")], check=True)
        render(model, qpos, work)
        pack(work, dataset, len(ticks))
        meta["simulation"] = dict(cameras={k:sensors.signature(k,sensors.is_scan(model)) for k in CAMERAS})
        meta["validation"].update(passed=True, full_video_decode=True)
        (dataset / "conversion_meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        dataset.rename(target)
    print(f"Exported {len(ticks)} frames to {target}")
