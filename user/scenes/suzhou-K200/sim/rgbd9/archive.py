"""Verify the paired observations and bundle the nine complete free trajectories."""
import argparse
import csv
import xml.etree.ElementTree as ET
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from turn_box.kvdb import sample_steps
from .align import PROFILE
from .assets import IDS, SIM, meta
from .dataset import FULL
from .mosaic import digest, FPS


def load(path):
    return json.loads(path.read_text())


def check(root, i, cell, replay, seq):
    folder = root / f'{i:02d}'
    video = load(folder/'video.json')
    info = load(folder/'summary.json')
    label = load(folder/'label-video.json')
    if not (meta(i) == info['scan'] == video['scan'] and
            IDS[i-1] == cell['id'] == replay['scan'] == info['scan']['id'] == seq['id'] and
            info['label_face'] == cell.get('label_face', '+Y') == seq['label_face'] and
            label['target'] == info['label'] and
            info['success'] and replay['success'] and seq['passed'] and label['passed'] and
            seq['trajectory_sha256'] == info['sha256']['trajectory.npz'] and
            replay['max_abs_qpos_error'] <= 1e-9 and
            video['profile_sha256'] == digest(root/'head-fit.json') == digest(PROFILE) and
            cell['sha256'] == video['sha256']['head.mp4']):
        raise ValueError(f'Mismatched inputs for cell {i}')
    for report in (info, video):
        for name, checksum in report['sha256'].items():
            if digest(folder/name) != checksum:
                raise ValueError(f'Changed file {folder/name}')
    with np.load(folder/'trajectory.npz', allow_pickle=False) as a, \
         np.load(folder/'observations.npz', allow_pickle=False) as obs:
        tick = sample_steps(a['time'])
        if not len(tick) == cell['frames'] == video['frames']:
            raise ValueError(f'Sensor clock mismatch in {folder}')
        np.testing.assert_array_equal(tick, obs['tick'])
        np.testing.assert_array_equal(obs['pts'], np.arange(len(tick))/FPS)
        if set(a.files) != set(replay['matching_fields']):
            raise ValueError(f'Missing replay fields for {folder}')
        for key in a.files:
            np.testing.assert_array_equal(a[key][tick], obs[key], err_msg=f'{i} {key}')
        if not np.all(obs['visible_carton_px'] > 0):
            raise ValueError(f'Missing carton in {folder}')
        x, y, w, h = obs['carton_xywh'].T
        border = np.min([x, y, 640-x-w, 480-y-h], axis=0)
        clipped = int((border == 0).sum())
        print(f"{i:02d} · {len(a['time'])} states · {len(tick)} frames · at border {clipped}")
        start = np.array(seq['start_xy_yaw'])*[1000.,1000.,1.]
        surface = {'roller':'滚筒','steel':'钢桌','straddling':'跨接缝'}[seq['initial_surface']]
        final = label['final']
        return [f'{i:02d}', cell['name'], cell['id'], *np.round(cell['size_ldh_mm'], 2),
                info['mass_kg'], *np.round(start,3), surface, info['label_face'],
                round(seq['tilt_deg'],3), round(seq['front_center_mm'],2),
                *np.round(seq['front_endpoints_mm'],2), info['duration_s'],
                round(info['turn_deg'],3), round(info['transfer_y_mm'],2),
                info['min_transport_seals'], round(info['min_collision_margin_mm'],2),
                round(info['max_outward_mm'], 3), round(final['facing_deg'],3),
                round(final['center_error_px'],3), len(a['time']), len(tick), clipped]


def main(root):
    grid, replay = load(root/'grid.json'), load(root/'replay.json')
    seq, batch = load(root/'sequence.json'), load(root/'batch.json')
    if (not all(r['passed'] for r in (batch, replay, seq, load(root/'labels.json'),
                                      load(root/'labels-video.json'))) or
            grid['sha256'] != digest(root/'K200-nine.mp4')):
        raise ValueError('Grid or rollout checks failed')
    rows = [check(root,i,cell,ep,phase) for i,cell,ep,phase in zip(
        range(1,10), grid['cells'], replay['episodes'], seq['episodes'], strict=True)]
    with (root/'index.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['编号','箱体','扫描 ID','长 mm','深 mm','高 mm','假设质量 kg',
                         '初始 X mm','初始 Y mm','初始偏航 °','初始支撑区','面单侧',
                         '相对输送方向偏角 °','近侧面中点距接缝 mm','近侧面最小 mm','近侧面最大 mm','时长 s',
                         '转角 °','沿 Y 平移 mm','带载最少密封杯数','碰撞箱最小桌沿余量 mm',
                         '扣除受控纠偏后回摆峰值 mm','终态面单朝向误差 °','终态水平居中误差 px',
                         '物理状态数','画面帧数','箱体触及画面边界帧数'])
        writer.writerows(rows)
    archive = root/'K200-trajectories.zip'
    temp = archive.with_suffix('.tmp.zip')
    with ZipFile(temp, 'w', compression=ZIP_STORED) as z:
        guide = (SIM.parent/'docs/rgbd9.md').read_text()
        z.writestr('README.md', guide.replace('(rgbd9-positions.png)', '(positions.png)'))
        z.write(SIM.parent/'config/rgbd9-seed2468.sha256', 'rgbd9-seed2468.sha256')
        for name in ('batch.json','replay.json','grid.json','index.csv','head-fit.json',
                     'alignment.jpg','positions.png','sequence.json','labels.json','labels.jpg',
                     'labels-video.json','labels-video.jpg'):
            z.write(root/name, name)
        for name in ('arm-paths.html','arm-paths.png'):
            if (root/name).is_file():
                z.write(root/name,name)
        for i in range(1, 10):
            xml = ET.parse(root/f'{i:02d}'/'scene.xml')
            for texture in xml.findall('asset/texture'):
                name = Path(texture.get('file',''))
                if name.is_relative_to('work/rgbd9/panels') and '..' not in name.parts:
                    z.write(SIM/name, name.as_posix())
            for name in ('summary.json','trajectory.npz','observations.npz','scene.xml','video.json',
                         'label.json','label-video.json'):
                src = root/f'{i:02d}'/name
                z.write(src, src.relative_to(root))
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise IOError('Archive integrity check failed')
    temp.replace(archive)
    print('Verified', archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=FULL)
    main(parser.parse_args().folder)
