"""Re-integrate specified scan starts with frozen plans and per-case physics seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2

from rgbd9 import full, labels, render, dataset
from turn_box import kvdb_dataset, kvdb_fisheye, dynamics
from turn_box.batch import save
from preferences import (final_alignment, write_arm_paths, wants_kvdb, add_kvdb_option,
                         add_arm_paths_option)
from . import collect


def load(path):
    return json.loads(path.read_text())


def run(task):
    source,root,n,slot,feedback = task
    cv2.setNumThreads(1)
    info = load(source/f'{slot:02d}'/'summary.json')
    log = {k:info[k] for k in ('slot','attempt','seed','plan','label_face')}
    i = info['scan']['index']
    folder = root / f'{n:02d}'
    folder.mkdir()
    if i != slot%10 or log['slot']!=slot:
        raise ValueError('Wrong baseline slot')
    try:
        failures = collect.run(folder,i,full.Pick(**info['plan']),log['label_face'],log,
                               feedback=feedback)
    except (ValueError, RuntimeError, AssertionError, IndexError) as exc:
        failures = [str(exc)]
    if failures:
        collect.reject(folder, failures)
    log.update(failures=failures,success=not failures)
    save(folder/'status.json',log)
    print('Trial',slot,failures or 'passed',flush=True)
    return log


def verify(folder):
    cv2.setNumThreads(1)
    row = load(folder/'summary.json')
    i = row['scan']['index']
    replay = full.replay((i,folder.parent,None), slot=int(folder.name))
    if not replay['success'] or replay['max_abs_qpos_error']>1e-9:
        raise ValueError(f'Replay mismatch in {folder}')
    return row


def cameras(folder):
    cv2.setNumThreads(1)
    i = load(folder/'summary.json')['scan']['index']
    if not (folder/'video.json').is_file():
        render.render(folder)
    if not labels.verify(i,video=True,folder=folder)[0]['passed']:
        raise ValueError(f'Label rejected by recorded RGB in {folder}')
    if not (folder/'fisheye_1.mp4').exists():
        kvdb_fisheye.render_fisheye(folder,folder/'fisheye_1.mp4')
    kvdb_dataset.prepare_cameras(folder,False)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=collect.ROOT)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--slots',type=int,nargs='+',default=[3,124,47])
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--open-loop',action='store_true',help='Disable servo and use stage plans with current approach clearance')
    parser.add_argument('--compare-only',action='store_true',help='Keep every trial without publishing')
    parser.add_argument('--resume',action='store_true',help='Resume verified physics through rendering')
    add_kvdb_option(parser)
    add_arm_paths_option(parser)
    args = parser.parse_args()
    root = args.folder.resolve()
    if root.parent != collect.ROOT.parent or len(set(args.slots)) != len(args.slots):
        parser.error('Use a new results subdirectory and distinct scan slots')
    limits = final_alignment().snapshot()
    if not args.resume:
        root.mkdir(exist_ok=False)
        tasks = [(args.source.resolve(),root,j,k,not args.open_loop)
                 for j,k in enumerate(args.slots,1)]
        with ProcessPoolExecutor(args.jobs) as pool:
            logs = list(pool.map(run,tasks))
        save(root/'trials.json',dict(slots=args.slots,feedback=not args.open_loop,
             final_alignment=limits,passed=sum(r['success'] for r in logs),total=len(logs),trials=logs))
    trials = load(root/'trials.json')
    if (trials['slots']!=args.slots or trials['feedback']==args.open_loop
            or trials.get('final_alignment') != limits):
        raise ValueError('Mismatched pilot settings')
    if args.compare_only:
        return
    if trials['passed']!=trials['total'] or len(args.slots)!=3 or len({k%10 for k in args.slots})!=3:
        raise ValueError('A review requires three accepted distinct cartons')
    folders = [root/f'{n:02d}' for n in range(1,4)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(verify,folders))
    if any(r['events'].get('final_alignment') != limits for r in rows):
        raise ValueError('Mismatched centering tolerances')
    save(root/'batch.json',dict(episodes=rows,passed=True,total=len(rows)))
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(cameras,folders))
    from .grid import compose
    compose(root,rows)
    write_arm_paths(args,root)
    if wants_kvdb(args):
        target = root.parent/'kvdb'/f'marvin_{root.name}_kvdb'
        if not target.exists():
            kvdb_dataset.publish(root,target,rows,task=dataset.TASK,
                simulation=dict(source='Suzhou K200 pilot',physics_hz=1000,
                                dynamics_model=dynamics.VERSION,source_slots=args.slots),
                inspect=lambda folder,row:dataset.inspect_scan(folder,row,full=True),
                render_missing=False)
        meta=load(target/'conversion_meta.json')
        episodes=meta['simulation']['episodes']
        for folder,item in zip(folders,episodes,strict=True):
            if item['events'].get('final_alignment') != limits:
                raise ValueError('Mismatched KVDB centering tolerances')
            paths=kvdb_dataset.prepare_cameras(folder,False)
            if (item['camera_sha256'] != {k:render.sha(p) for k,p in paths.items()} or
                    item['trajectory_sha256']!=render.sha(folder/'trajectory.npz')):
                raise ValueError('Mismatched existing KVDB')
        kvdb_dataset.verify_cache(target,episodes)


if __name__=='__main__':
    main()
