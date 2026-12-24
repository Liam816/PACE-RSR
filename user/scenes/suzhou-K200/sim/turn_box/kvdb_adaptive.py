"""Export only a fully accepted legacy nine-trial multi-label comparison."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from build import D, DT
from . import kvdb_dataset

TASK = ("Use the right arm to pull and turn the carton by suction on a short side. "
        "When a label faces the head camera, release, peel away and center the "
        "carton with a right-arm side push without suction.")


def inspect(folder, row):
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as raw:
        if (not bool(raw['stage_complete']) or int(raw['seed']) != row['seed']
                or str(raw['label_code']) != row['label'] or not row['label']
                or int(raw['return_start_i']) != row['events']['return_start_i']):
            raise ValueError(f'Inconsistent legacy trajectory in {folder}')
    info = dict(seed=row['seed'], start=row['start'], label=row['label'],
                peak_seals=row['peak_seals'], final=row['checks']['camera']['final'])
    return info, row['events']['return_start_i']


def export(root):
    batch = json.loads((root / 'batch.json').read_text())
    rows = batch['trials']
    if (batch['attempts'] != 9 or len(rows) != 9 or batch['successes'] != 9
            or not all(r['success'] is True and r['complete'] is True
                       and not r['errors'] and not r['unexpected'] for r in rows)):
        print(f"本批通过 {batch['successes']}/9，保留审阅结果，未导出 KVDB。")
        return
    replay = json.loads((root / 'replay.json').read_text())
    obs = json.loads((root / 'observations-check.json').read_text())
    masses = set()
    for i, (seed, row, result, video) in enumerate(zip(batch['seeds'], rows, replay, obs, strict=True), 1):
        slot = root / f'{i:02d}'
        if (not (seed == row['seed'] == result['seed'] == video['seed'])
                or result['success'] is not True or result['mode'] != 'replay'
                or result['samples'] != row['samples'] or result['reproduced_violations']
                or row['dt'] != DT or not video['observations_aligned']
                or video['frames'] != json.loads((slot / 'video.json').read_text())['frames']):
            raise ValueError(f'Legacy replay or observation mismatch in {slot}')
        box = ElementTree.parse(slot / 'scene.xml').find(".//geom[@name='carton_collision']")
        masses.add(float(box.attrib['mass']))
    if len(masses) != 1:
        raise ValueError('Inconsistent carton mass in legacy batch')
    simulation = dict(source='K200 multi-label turn_box', mass_kg=masses.pop(),
                      physics_hz=round(1 / DT), adaptive=batch['adaptive'], paired='starts' in batch,
                      cameras={'top': 'photo.render.Camera', 'fisheye_1': 'optics.Render(2,2)'})
    target = D / 'results/kvdb' / f'marvin_{root.name}_kvdb'
    return kvdb_dataset.publish(root, target, rows, task=TASK, simulation=simulation, inspect=inspect)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    export(parser.parse_args().root)
