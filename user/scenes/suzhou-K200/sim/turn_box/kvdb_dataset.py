"""Publish a checked simulation batch as a single Marvin v3 dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import mujoco as mj
import numpy as np

from build import D
from photo.engine import sha
from rollout.review import check_stream
from . import kvdb
from .batch import save
from .setup_audit import series
from .setups import Setup, check_layout
from .task import Start

TASK = ("Use right-arm suction to turn the carton, release it and use alternating "
        "side pushes to center it with its shipping label facing the head camera.")


def check_slot(folder, row):
    if not row['success'] or row['failures'] or row['mass_kg'] != 15:
        raise ValueError(f'Unchecked or unsuccessful episode {folder}')
    checks = row['checks']
    if (row['table']['outside_steps'] or checks['loaded']['min_seals'] < 12
            or checks['contacts']['simultaneous_steps'] or row['max_outward_mm'] > .05
            or checks['optical']['observed_grip'] != row['grip_face']
            or 'square_i' not in checks['approach']
            or not all(a['passed'] for a in checks['approach'].values())):
        raise ValueError(f'Failed trajectory constraints in {folder}')
    return series(folder)


def prepare_cameras(folder, render_missing):
    head = folder/'head.mp4'
    fish = folder/'fisheye_1.mp4'
    if render_missing and not head.exists():
        from .collect_varied import render_head
        render_head(folder)
    if render_missing and not fish.exists():
        from .kvdb_fisheye import render_fisheye
        render_fisheye(folder,fish)
    return {'top':head, 'fisheye_1':fish}


def checked_columns(folder, row, paths):
    video = json.loads((folder/'video.json').read_text())
    hashes = video['sha256']
    for name in ('head.mp4','observations.npz','trajectory.npz','scene.xml'):
        if sha(folder/name) != hashes[name]:
            raise ValueError(f'Changed camera source {folder/name}')
    model = mj.MjModel.from_xml_path(str(folder.resolve()/'scene.xml'))
    with np.load(folder/'trajectory.npz',allow_pickle=False) as a, \
            np.load(folder/'observations.npz',allow_pickle=False) as obs:
        ticks = kvdb.sample_steps(a['time'])
        if video['frames'] != len(ticks) or video['fps'] != kvdb.FPS:
            raise ValueError(f'Unexpected source frame count or rate in {folder}')
        np.testing.assert_array_equal(obs['tick'],ticks)
        np.testing.assert_array_equal(obs['pts'],np.arange(len(ticks))/kvdb.FPS)
        source = dict(ctrl=a['ctrl'], valves=a['valves'],
                      return_start_i=row['events']['return_start_i'])
        states = a['qpos'][ticks]
        np.testing.assert_array_equal(states,obs['qpos'])
        for key in ('ctrl','valves'):
            np.testing.assert_array_equal(source[key][ticks],obs[key])
        cols = kvdb.telemetry(model,source,ticks,states)
    for path in paths.values():
        check_stream(path,(640,480),len(ticks))
    return cols, hashes['trajectory.npz']


def verify_cache(dataset, episodes):
    """Read back the cache and binary records independently, including every MP4 byte."""
    cache = (dataset/'data.kvdb.cache').read_text().splitlines()
    raw = dataset/'data.kvdb'
    cursor = 0
    with raw.open('rb') as stream:
        for i, info in enumerate(episodes):
            for camera in kvdb.CAMERAS:
                key = f'{camera}/{i:04d}'.encode('ascii')
                length, = struct.unpack('<Q',stream.read(8))
                if length != len(key) or stream.read(length) != key:
                    raise ValueError(f'Invalid key {key!r}')
                pos = stream.tell()
                size, = struct.unpack('<Q',stream.read(8))
                if cache[cursor] != f'{key.decode()},{pos},{size}':
                    raise ValueError(f'Unmatched offset for {key!r}')
                digest = hashlib.sha256()
                remaining = size
                while remaining:
                    block = stream.read(min(remaining,1024**2))
                    if not block:
                        raise ValueError(f'Truncated payload for {key!r}')
                    digest.update(block)
                    remaining -= len(block)
                if digest.hexdigest() != info['camera_sha256'][camera]:
                    raise ValueError(f'Video mismatch for {key!r}')
                cursor += 1
        if stream.read(1) or cursor != len(cache):
            raise ValueError('Trailing KVDB records or offsets')


def export(root, target, *, render_missing=False, expect=None):
    root, target = root.resolve(), target.resolve()
    if target.exists():
        raise FileExistsError(target)
    python = kvdb.label_python()
    batch = json.loads((root/'batch.json').read_text())
    rows = batch['trials']
    if (not rows or len(rows) != batch['total'] or batch['passed'] != len(rows)
            or (expect is not None and len(rows)!=expect)):
        raise ValueError('Expected a complete, accepted batch')
    slots = [root/f'{i+1:02}' for i in range(len(rows))]
    if sorted(p for p in root.glob('[0-9][0-9]') if p.is_dir()) != slots:
        raise ValueError('Missing or extra episode directories')
    for offset in range(0,len(rows),9):
        check_layout([(Setup(**r['setup']),Start(**r['start'])) for r in rows[offset:offset+9]])
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.marvin-') as tmp:
        dataset = Path(tmp)/'dataset'
        dataset.mkdir()
        columns = Path(tmp)/'columns'
        columns.mkdir()
        streams, episodes, errors, warnings = [], [], {}, []
        for i, (folder,row) in enumerate(zip(slots,rows,strict=True)):
            if json.loads((folder/'summary.json').read_text()) != row:
                raise ValueError(f'Incorrect batch entry for {folder}')
            info = check_slot(folder,row)
            paths = prepare_cameras(folder,render_missing)
            cols, trajectory_hash = checked_columns(folder,row,paths)
            if i==0:
                meta = kvdb.metadata(root,dataset,cols)
            n = len(cols['joint_state'])
            streams.append((paths,n))
            info.update(index=i,frames=n,trajectory_sha256=trajectory_hash,
                        camera_sha256={k:sha(v) for k,v in paths.items()})
            episodes.append(info)
            error = float(abs(cols['joint_state']-cols['act_joint_state']).max())
            errors[str(i)] = error
            if error > meta['validation']['max_joint_error_deg']:
                warnings.append(f'Episode {i} max joint error {error:.6f} deg')
            np.savez(columns/f'{i:04}.npz',**cols)
            print('Checked',folder.name,n,'frames',flush=True)
        if len({e['trajectory_sha256'] for e in episodes}) != len(rows):
            raise ValueError('Duplicate trajectory')
        subprocess.run([python,'-I',str(Path(__file__).with_name('kvdb_labels.py')),
                        str(columns),str(dataset/'label.pkl')],check=True)
        kvdb.pack_streams(dataset,streams)
        verify_cache(dataset,episodes)
        meta.update(converted_frame_count=sum(e['frames'] for e in episodes),
                    converted_episode_count=len(rows),
                    episode_index_map={str(i):i for i in range(len(rows))},
                    tasks={'0':TASK},episode_tasks={str(i):[TASK] for i in range(len(rows))},
                    simulation=dict(source='K200',mass_kg=15,physics_hz=1000,
                                    cameras={'top':'photo.render.Camera','fisheye_1':'optics.Render(2,2)'},
                                    episodes=episodes))
        meta['validation'].update(observed_max_joint_error_deg=errors,joint_warnings=warnings,
                                  passed=True,full_video_decode=True,video_payloads_verified=True)
        save(dataset/'conversion_meta.json',meta)
        dataset.rename(target)
    print('Exported',len(rows),'episodes',meta['converted_frame_count'],'frames to',target)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('target',type=Path)
    cli.add_argument('--expect',type=int)
    cli.add_argument('--render-missing',action='store_true')
    args = cli.parse_args()
    export(args.root,args.target,render_missing=args.render_missing,expect=args.expect)
