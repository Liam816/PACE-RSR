"""K200 arm trajectories in MuJoCo world coordinates, independent of the video clock."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

# Episode colours are shared between the two arms and all outputs. Keep this order.
PALETTE = ('#36D9EF', '#FF963D', '#F678BF', '#41DE99', '#FFD84C',
           '#B19BFF', '#FF5F5E', '#599BFF', '#BBE650', '#EFF4FA')
POINTS = ('TCP', '吸盘中心', 'J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7')
TOLERANCE_MM = 0.5


def color(slot):
    """Use the same one-based slot numbers as the rollout directory."""
    return PALETTE[(slot - 1) % len(PALETTE)]


def world_positions(model, qpos, pads):
    """Compute both TCP origins and 14 actual joint anchors for every physics tick."""
    if qpos.shape != (len(pads), model.nq) or pads.shape != (len(qpos), 2, 3):
        raise ValueError('Invalid qpos or pad shape')
    tcp = [model.body(f'TCP_Link_{s}').id for s in 'LR']
    joints = [[model.joint(f'Joint{j}_{s}').id for j in range(1, 8)] for s in 'LR']
    state = mj.MjData(model)
    xyz = np.empty((len(qpos), 2, len(POINTS), 3))
    xyz[:, :, 1] = pads
    for q, frame in zip(qpos, xyz, strict=True):
        state.qpos[:] = q
        mj.mj_kinematics(model, state)
        frame[:, 0] = state.xpos[tcp]
        frame[:, 2:] = state.xanchor[joints]
    if not np.isfinite(xyz).all():
        raise ValueError('Non-finite arm coordinates')
    return xyz


def simplify(xyz):
    """Bound 3D error at *every* original tick, including quantization to 0.1 mm.

    The viewer interpolates in time. Share knots between arms and landmarks to
    keep them synchronized, retain both endpoints and preserve stationary holds.
    """
    n = len(xyz)
    keep = np.unique(np.r_[np.arange(0, n, 100), n - 1])
    source = xyz.reshape(n, -1) * 10000
    t = np.arange(n)
    while True:
        quantized = np.rint(source[keep]).astype(np.int32)
        error = np.zeros(n)
        for j in range(0, source.shape[1], 3):
            squared = np.zeros(n)
            for k in range(j, j + 3):
                squared += (np.interp(t, keep, quantized[:, k]) - source[:, k]) ** 2
            np.maximum(error, squared, out=error)
        maximum = np.sqrt(error.max()) / 10
        if maximum <= TOLERANCE_MM:
            return np.column_stack((keep, quantized)), float(maximum)
        refine = np.maximum.reduceat(error, keep)[:-1] > (10 * TOLERANCE_MM) ** 2
        keep = np.sort(np.r_[keep, (keep[:-1] + np.diff(keep) // 2)[refine]])


def measure(model, data, info, slot):
    time, qpos, pads = data['time'], data['qpos'], data['pads']
    if not len(qpos) or time.shape != (len(qpos),) or not np.allclose(
            time, np.arange(len(qpos)) / 1000, atol=1e-9, rtol=0):
        raise ValueError('Expected a K200 trajectory sampled from time zero at 1 kHz')
    xyz = world_positions(model, qpos, pads)
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0)
    knots, error = simplify(xyz)
    scan = info.get('scan', {})
    title = scan.get('name') or (f"种子 {info['seed']}" if 'seed' in info else '轨迹')
    return dict(slot=slot, name=title, scan=scan.get('id'), success=info.get('success', True),
                color=color(slot), samples=len(qpos), length_m=lengths.round(6).tolist(),
                max_error_mm=error, frames=knots.tolist())


def read(folder, slot):
    info = folder / 'summary.json'
    if not info.exists():
        info = folder / 'metrics.json'
    model = mj.MjModel.from_xml_path(str(folder / 'scene.xml'))
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
        return measure(model, data, json.loads(info.read_text()), slot)


def write(output, episodes):
    from .preview import preview
    if not episodes:
        raise ValueError('No arm trajectories')
    payload = dict(points=POINTS, palette=PALETTE, frame='MuJoCo world',
                   columns='time_ms then 0.1 mm XYZ for each point, left then right',
                   episodes=episodes)
    contents = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('viewer.html').read_text()
    html = template.replace('__TRAJECTORIES__', contents.replace('<', r'\u003c'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        page, png = Path(tmp)/'arm-paths.html', Path(tmp)/'arm-paths.png'
        page.write_text(html, encoding='utf-8')
        preview(episodes, png)
        page.replace(output/page.name)
        png.replace(output/png.name)
    print('3D arm paths', len(episodes), 'episodes in', output, flush=True)


def export(root, output=None):
    root = Path(root)
    if (root/'trajectory.npz').is_file():
        episodes = [read(root, 1)]
    else:
        batch = json.loads((root/'batch.json').read_text())
        rows = batch.get('episodes', batch.get('trials'))
        if not rows or len(rows) != batch.get('total', len(rows)):
            raise ValueError('Incomplete arm trajectory batch')
        episodes = [read(root/f'{i:02d}', i) for i in range(1, len(rows)+1)]
    write(root if output is None else output, episodes)
