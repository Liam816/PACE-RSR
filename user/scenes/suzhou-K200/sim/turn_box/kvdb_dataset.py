"""Publish a checked simulation batch as a single Marvin v3 dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_STORED

import mujoco as mj
import numpy as np

from build import D
from photo.engine import sha
from turn_box import dynamics
from photo import sensors
from rollout.review import check_stream
from . import kvdb, feedback
from .batch import save
from .setup_audit import series
from .setups import Setup, check_layout
from .task import Start

TASK = ("Use right-arm suction to turn the carton, release it and use alternating "
        "side pushes to center it with its shipping label facing the head camera.")


def check_slot(folder, row):
    dynamics.verify(folder, row)
    if not row['success'] or row['failures']:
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
    if head.exists():
        info = sensors.check_signature(folder, 'top')
        for name in ('scene.xml', 'trajectory.npz', head.name):
            if info['sha256'][name] != sha(folder/name):
                raise ValueError(f'Changed head source {folder/name}')
    provenance = fish.with_suffix('.json')
    if fish.exists() and not provenance.is_file():
        raise ValueError(f'Cannot verify cached video without {provenance}')
    if provenance.exists():
        hashes = sensors.check_signature(folder, 'fisheye_1')['sha256']
        for name in ('scene.xml', 'trajectory.npz', fish.name):
            if hashes[name] != sha(folder/name):
                raise ValueError(f'Changed fisheye source {folder/name}')
    return {'top':head, 'fisheye_1':fish}


def pack_dataset(dataset, folder):
    """Write a checked transport copy next to the trajectory archive."""
    dest = folder / (dataset.name + '.zip')
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / dest.name
        with ZipFile(path, 'w', compression=ZIP_STORED) as archive:
            for source in sorted(dataset.rglob('*')):
                if source.is_file():
                    archive.write(source, source.relative_to(dataset.parent))
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise IOError(f'Invalid KVDB archive {path}')
        dest.hardlink_to(path)
    return dest


def checked_columns(folder, row, paths, *, return_start_i=None):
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
        if return_start_i is None:
            return_start_i = row['events']['return_start_i']
        if not 0 < return_start_i < len(a['time']):
            raise ValueError(f'Invalid return phase for {folder}')
        source = dict(ctrl=a['ctrl'], valves=a['valves'], return_start_i=return_start_i)
        states = a['qpos'][ticks]
        np.testing.assert_array_equal(states,obs['qpos'])
        for key in ('ctrl','valves'):
            np.testing.assert_array_equal(source[key][ticks],obs[key])
        cols = kvdb.telemetry(model,source,ticks,states)
        if 'feedback' in row.get('events', {}):
            events = row['events']
            if not feedback.validate(events, a['touch']):
                raise ValueError(f'Invalid feedback history in {folder}')
            cols.update(feedback.columns(events['feedback'],ticks,return_start_i))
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
    batch = json.loads((root/'batch.json').read_text())
    rows = batch['trials']
    if (not rows or len(rows) != batch['total'] or batch['passed'] != len(rows)
            or (expect is not None and len(rows)!=expect)):
        raise ValueError('Expected a complete, accepted batch')
    # Fixed-pose regressions deliberately use a single grip and label pair.
    for offset in range(0,len(rows),9):
        group = [(Setup(**r['setup']),Start(**r['start'])) for r in rows[offset:offset+9]]
        if any(cfg.variant >= 0 for cfg, _ in group):
            check_layout(group)
    def inspect(folder, row):
        return check_slot(folder, row), row['events']['return_start_i']
    simulation = dict(source='K200',mass_kg=15,physics_hz=1000)
    return publish(root, target, rows, task=TASK, simulation=simulation,
                   inspect=inspect, render_missing=render_missing)


def publish(root, target, rows, *, task, simulation, inspect, render_missing=True):
    """Keep task-specific checks separate from the common Marvin v3 writer."""
    root, target = root.resolve(), target.resolve()
    if target.exists():
        raise FileExistsError(target)
    if not rows or any(r.get('success') is not True for r in rows):
        raise ValueError('Will not label incomplete or failed episodes as successful')
    slots = [root/f'{i+1:02}' for i in range(len(rows))]
    if {p for p in root.iterdir() if p.is_dir() and p.name.isdecimal()} != set(slots):
        raise ValueError('Missing or extra episode directories')
    checked = []
    for folder,row in zip(slots,rows,strict=True):
        if json.loads((folder/'summary.json').read_text()) != row:
            raise ValueError(f'Incorrect batch entry for {folder}')
        checked.append(inspect(folder, row))
    python = kvdb.label_python()
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.marvin-') as tmp:
        dataset = Path(tmp)/'dataset'
        dataset.mkdir()
        columns = Path(tmp)/'columns'
        columns.mkdir()
        streams, episodes, errors, warnings = [], [], {}, []
        for i, (folder,row) in enumerate(zip(slots,rows,strict=True)):
            info, return_start_i = checked[i]
            paths = prepare_cameras(folder,render_missing)
            cols, trajectory_hash = checked_columns(folder,row,paths,return_start_i=return_start_i)
            if i==0:
                meta = kvdb.metadata(root,dataset,cols)
            n = len(cols['joint_state'])
            streams.append((paths,n))
            if 'final_alignment' in row.get('events',{}):
                info['final_alignment'] = row['events']['final_alignment']
            if 'dynamics' in row:
                info.update(mass_kg=row['mass_kg'], dynamics=row['dynamics'])
            info.update(alignment={k:sensors.signature(k, bool(row.get('scan'))) for k in paths},
                        index=i,frames=n,trajectory_sha256=trajectory_hash,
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
                    tasks={'0':task},episode_tasks={str(i):[task] for i in range(len(rows))},
                    simulation=dict(simulation,episodes=episodes,cameras=kvdb.CAMERAS,
                                    visual_alignment=sensors.alignment()))
        meta['validation'].update(observed_max_joint_error_deg=errors,joint_warnings=warnings,
                                  passed=True,full_video_decode=True,video_payloads_verified=True)
        if any(r.get('events',{}).get('feedback') for r in rows):
            meta['simulation']['feedback_phases'] = dict(enumerate(feedback.PHASES))
            meta['simulation']['feedback_hand'] = {'0':'idle','1':'left','2':'right'}
        save(dataset/'conversion_meta.json',meta)
        dataset.rename(target)
    print('Exported',len(rows),'episodes',meta['converted_frame_count'],'frames to',target)
    return target


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('target',type=Path)
    cli.add_argument('--expect',type=int)
    cli.add_argument('--render-missing',action='store_true')
    args = cli.parse_args()
    export(args.root,args.target,render_missing=args.render_missing,expect=args.expect)
