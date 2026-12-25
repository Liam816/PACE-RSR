"""Publish RGB-D scans in the same two-camera format as K200 varied rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from build import D
from photo.engine import sha
from preferences import final_alignment
from turn_box import dynamics
from turn_box.kvdb_dataset import publish
from turn_box.recovery_audit import transport
from . import labels
from .assets import IDS, meta

FULL = D / 'results/rgbd9-band'
SHORT = D / 'results/rgbd9'
TASK = ('Pull the carton with right-arm suction. Present its designated shipping label '
        'to the head camera, observe and correct the position and angle as needed '
        'and return both arms home.')
PICK_ONLY = ('Start with the wrist already rotated. Use right-arm suction to drag '
             'and turn the carton, release it, and retract to the ready pose.')


def load(path):
    return json.loads(path.read_text())


def verified_recovery(folder, row):
    """Recompute physical evidence before publishing or reusing a cached dataset."""
    ev = row['events']
    if 'suction_recovery' not in ev:
        if row.get('seal_breaks') or 'suction_recovery' in row:
            raise ValueError(f'Unexplained loss of grip in {folder}')
        return None
    if (row['task'] != 'dual_arm_turn_and_center' or not row['success']
            or not all(row['checks'].values()) or row.get('unexpected')
            or not row['peak_powered_utilization'] <= 1.):
        raise ValueError(f'Invalid recovery trajectory in {folder}')
    with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
        evidence = transport(data, ev)
    replay = load(folder/'replay.json')
    if (not all(evidence[k] for k in ('held', 'released', 'pull', 'turn'))
            or row.get('suction_recovery') != evidence
            or row['min_transport_seals'] != evidence['min_seals']
            or not replay['success'] or not replay['max_abs_qpos_error'] <= 1e-9
            or replay.get('final_alignment') != ev.get('final_alignment')
            or replay.get('suction_recovery') != evidence):
        raise ValueError(f'Unverified suction recovery in {folder}')
    return evidence


def inspect_scan(folder, row, full):
    i = row['scan']['index']
    scan = meta(i)
    dynamics.verify(folder, row)
    if row['scan']['id'] != IDS[i-1] or not row['success']:
        raise ValueError(f'Unmatched or unaccepted scan {folder}')
    if row.get('unexpected') or not all(row['checks'].values()):
        raise ValueError(f'Invalid trajectory checks {folder}')
    video = load(folder/'video.json')
    for key in ('scene.xml', 'trajectory.npz'):
        if row['sha256'][key] != video['sha256'][key] or sha(folder/key) != row['sha256'][key]:
            raise ValueError(f'Input changed: {folder/key}')
    if not (folder/'head.mp4').is_file() or video['scan']['id'] != scan['id']:
        raise ValueError('The scan-specific head video must be rendered first')
    ev = row['events']
    info = dict(slot=folder.name, scan=scan, events=ev, task=row['task'],
                min_transport_seals=row['min_transport_seals'], turn_deg=row['turn_deg'])
    evidence = verified_recovery(folder, row)
    if evidence is not None:
        info['suction_recovery'] = evidence
    if full:
        if row['task'] != 'dual_arm_turn_and_center':
            raise ValueError(f'Expected a full dual-arm task in {folder}')
        if 'final_alignment' in ev:
            info['final_alignment'] = final_alignment(ev).snapshot()
        for name, recorded in (('label.json', False), ('label-video.json', True)):
            label = load(folder/name)
            if not labels.verified(label, row, video=recorded):
                raise ValueError(f'Unverified label {folder/name}')
        from .infeed import describe
        from .sequence import metric_pose
        info.update(label=label['target'], final=label['final'], seed=row['seed'],
                    label_face=row['label_face'], infeed=describe(i,*metric_pose(np.asarray(row['initial_pose']))),
                    initial_pose=row['initial_pose'], final_pose=row['final_pose'],
                    grip_face=row['grip_face'], max_outward_mm=row['max_outward_mm'])
        return info, ev['return_start_i']
    if row['task'] != 'right_arm_side_turn_release' or 'square_i' in ev:
        raise ValueError('Unexpected task for a pickup-only dataset')
    # The short episode returns to READY, never to the recorder Home pose.
    return info, ev['peel_end_i']


def export(root, *, full=True, target=None):
    root = Path(root).resolve()
    batch = load(root/'batch.json')
    replay = load(root/'replay.json')
    if not (batch['passed'] and replay['passed'] and len(batch['episodes']) == len(IDS)):
        raise ValueError('Require nine successful and replayed scans')
    if full:
        audit = load(root/'sequence.json')
        if not audit['passed'] or not audit['distribution']['passed']:
            raise ValueError('Full task or position diversity validation failed')
        for row, sequence in zip(batch['episodes'],audit['episodes'],strict=True):
            if (sequence['trajectory_sha256'] != row['sha256']['trajectory.npz'] or
                    sequence.get('final_alignment') != row['events'].get('final_alignment') or
                    sequence.get('suction_recovery') != row.get('suction_recovery') or
                    sequence['events'] != row['events'] or not sequence['passed']):
                raise ValueError('The sequence report belongs to another rollout')
    for i, (row, check) in enumerate(zip(batch['episodes'], replay['episodes'], strict=True), 1):
        if (check['index'] != i or check['scan'] != IDS[i-1] or not check['success'] or
                check.get('suction_recovery') != row.get('suction_recovery') or
                check['max_abs_qpos_error'] > 1e-9):
            raise ValueError(f'Unverified dynamics for slot {i}')
    sim = dict(source='K200 RGB-D', task_type='label_turn_square' if full else 'pickup_only',
               mass_kg=15, mass_assumed=True, physics_hz=1000)
    if full:
        sim['initial_poses'] = audit['distribution']
        sim['diverse_comparison'] = audit['diverse_comparison']
    else:
        sim['return_pose'] = 'READY'
    if target is None:
        target = D/'results/kvdb'/f'marvin_{root.name}_kvdb'
    return publish(root, target, batch['episodes'], task=TASK if full else PICK_ONLY,
                   simulation=sim, inspect=lambda folder,row: inspect_scan(folder,row,full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pickup-only',action='store_true', help='Explicitly export archived short tasks')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--target', type=Path)
    args = parser.parse_args()
    export(args.folder or (SHORT if args.pickup_only else FULL),
           full=not args.pickup_only, target=args.target)
