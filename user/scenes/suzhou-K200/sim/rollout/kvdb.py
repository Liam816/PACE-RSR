"""Export an accepted legacy dual-suction rollout on its original camera clock."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from build import D, DT
from photo.engine import sha
from photo import sensors
from turn_box import kvdb
from turn_box.kvdb_dataset import verify_cache
from turn_box.kvdb_fisheye import render_poses
from .control import CELL, scene
from .review import OUT, check_stream

TASK = ("Pull and turn the carton by its short side with right-arm suction. "
        "Use left-arm top suction to face both labels toward the head camera. "
        "With suction off, push with both arms to center the carton.")


def checked_episode(folder):
    # rollout.verify writes the hashes only after independent control replay,
    # visibility checks on both labels, and decoding both videos.
    report = json.loads((folder / 'verification.json').read_text())
    for name in ('episode.npz', 'actions_1khz.npz', 'head.mp4', 'K200-rollout.mp4'):
        if sha(folder / name) != report['sha256'][name]:
            raise ValueError(f'Changed legacy rollout file {folder / name}')
    with np.load(folder / 'episode.npz', allow_pickle=False) as obs, \
            np.load(folder / 'actions_1khz.npz', allow_pickle=False) as actions:
        qpos, ticks = obs['qpos'], obs['tick']
        seed, phases = int(obs['seed']), obs['phase']
        home = np.flatnonzero(phases == '双臂回位')
        n = len(qpos)
        if (not len(home) or phases[-1] != '完成' or report['decoded_per_video'] != n
                or int(actions['seed']) != seed or float(actions['dt']) != DT):
            raise ValueError('Inconsistent or incomplete legacy rollout')
        # Unlike turn_box, rollout.collect takes the nearest millisecond.
        times = np.arange(n) / kvdb.FPS
        np.testing.assert_array_equal(obs['time'], times)
        np.testing.assert_array_equal(ticks, np.rint(times / DT).astype(int))
        np.testing.assert_array_equal(obs['physics_time'], ticks * DT)
        np.testing.assert_array_equal(qpos[0], actions['initial_qpos'])
        src = dict(ctrl=actions['ctrl'], valves=actions['valves'], return_start_i=ticks[home[0]])
        for key in ('ctrl', 'valves'):
            np.testing.assert_array_equal(obs[key], src[key][ticks])
        model = scene(seed)
        cols = kvdb.telemetry(model, src, ticks, qpos)
    check_stream(folder / 'head.mp4', (640, 480), n)
    info = dict(index=0, frames=n, seed=seed, trajectory_sha256=report['sha256']['episode.npz'],
                actions_sha256=report['sha256']['actions_1khz.npz'],
                camera_sha256={'top': report['sha256']['head.mp4']})
    return model, qpos, cols, info


def export(folder=OUT, target=None):
    python = kvdb.label_python()
    folder = folder.resolve()
    if target is None:
        stamp = datetime.fromtimestamp((folder / 'episode.npz').stat().st_mtime)
        target = D / 'results/kvdb' / f'marvin_legacy_{stamp:%Y%m%d_%H%M%S_%f}_kvdb'
    if target.exists():
        raise FileExistsError(target)
    model, qpos, cols, info = checked_episode(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.marvin-') as tmp:
        work = Path(tmp)
        dataset = work / 'dataset'
        dataset.mkdir()
        meta = kvdb.metadata(folder, dataset, cols)
        np.savez(work / 'columns.npz', **cols)
        subprocess.run([python, '-I', str(Path(kvdb.__file__).with_name('kvdb_labels.py')),
                        str(work / 'columns.npz'), str(dataset / 'label.pkl')], check=True)
        paths = {'top': folder / 'head.mp4', 'fisheye_1': work / 'fisheye_1.mp4'}
        render_poses(model, qpos, paths['fisheye_1'])
        info['camera_sha256']['fisheye_1'] = sha(paths['fisheye_1'])
        kvdb.pack_streams(dataset, [(paths, len(qpos))])
        verify_cache(dataset, [info])
        meta.update(tasks={'0': TASK}, episode_tasks={'0': [TASK]},
                    simulation=dict(source='K200 rollout-legacy', mass_kg=float(model.body('carton').mass[0]),
                                    physics_hz=round(1 / DT), sampling='nearest physics step',
                                    scene_sha256=sha(CELL), episodes=[info],
                                    cameras={k:sensors.signature(k) for k in sensors.CAMERAS}))
        meta['validation'].update(passed=True, full_video_decode=True, video_payloads_verified=True)
        (dataset / 'conversion_meta.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
        dataset.rename(target)
    print('Exported', len(qpos), 'frames to', target)
    return target


if __name__ == '__main__':
    export()
