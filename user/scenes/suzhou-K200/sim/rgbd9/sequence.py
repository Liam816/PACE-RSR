"""Audit physical infeed positions, handovers, side pushes and end poses."""
import argparse
from collections import ChainMap
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from build import AJ, SEAM
from fonts import font
from photo.engine import sha
from preferences import LEGACY_ALIGNMENT, final_alignment
from tables import DEPTH, DECK_LENGTH, LINE_LENGTH
from turn_box.scene import HOME, NEAR
from turn_box.recovery_audit import transport
from . import assets, labels, infeed, turns
from .dataset import FULL
from .mosaic import BOXES


def load(path):
    return json.loads(path.read_text())


def metric_pose(q):
    yaw = Rotation.from_quat(np.roll(q[-4:], -1)).as_euler('ZYX', degrees=True)[0]
    return np.array([*q[-7:-5], yaw])


def footprint(i, pose):
    x, y, yaw = pose
    if i==10:
        from build import HALF
        a,b=HALF[:2]
    else:
        a, b = assets.half(i)[:2]
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    return np.array([[a,b], [-a,b], [-a,-b], [a,-b]]) @ [[c,s],[-s,c]] + [x,y]


def panel(i, model, q, face='+Y'):
    d = mj.MjData(model)
    d.qpos[:] = q
    mj.mj_forward(model, d)
    xyz = labels.vision.world(d, labels.points(i, face))
    return dict(facing_deg=float(labels.vision.facing(d, {'normal':labels.normal(face)})),
                visible=labels.visibility(model,d,xyz[4:]))


def audit(i, folder):
    summary = load(folder/'summary.json')
    ev = summary['events']
    face = summary['label_face']
    order = turns.stages(ev)
    indices = [ev[k+'_i'] for k in ('turn_end','approach','on','pull','off','peel_end')]
    indices += [ev[k] for k,_ in order]
    indices += [ev[k+'_i'] for k in ('lock','return_start','return')]
    row = dict(label_face=face, index=i, id=assets.IDS[i-1], task=summary['task'], events=ev,
               trajectory_sha256=sha(folder/'trajectory.npz'))
    with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
        q, touch, valves, sealed = (data[k] for k in ('qpos','touch','valves','sealed'))
        home_err = np.max(abs(q[[0,-1]][:,AJ]-HOME),axis=1)
        start, end = metric_pose(q[0]), metric_pose(q[-1])
        corners = footprint(i,start)
        initial = ('roller' if corners[:,1].max() <= SEAM else
                   'steel' if corners[:,1].min() >= SEAM else 'straddling')
        pull, off, left, right, back = [ev[k+'_i'] for k in (
            'pull','off','push','square','return_start')]
        yaws = np.rad2deg(np.unwrap(Rotation.from_quat(np.roll(q[:,-4:],-1,axis=1))
                                   .as_euler('ZYX')[:,0]))
        powered = yaws[off]-yaws[pull]
        passive = yaws[-1]-yaws[off]
        evidence = transport(ChainMap(dict(qpos=q, touch=touch, valves=valves, sealed=sealed), data), ev)
        min_seals = evidence['min_seals']
        if 'suction_recovery' in ev:
            row['suction_recovery'] = evidence
        m = mj.MjModel.from_xml_path(str(folder/'scene.xml'))
        before = panel(i, m, q[0], face)
        turned = panel(i, m, q[right], face)
        row.update(label_at_start=before, label_before_square=turned)
        strokes = {}
        stages = [(name[:-2], hand, ev[name]) for name, hand in order]
        for (name, hand, j), k in zip(stages, [s[2] for s in stages[1:]]+([back] if stages else []), strict=True):
            if k <= j:
                raise ValueError(f'Unexpected contact order for {folder}')
            strokes[name] = dict(touch_ms=int(touch[j:k,hand].sum()),
                                 other_ms=int(touch[j:k,1-hand].sum()),
                                 yaw_change_deg=float(yaws[k]-yaws[j]),
                                 dy_mm=float((q[k,-6]-q[j,-6])*1000))
        dy, yaw_error = labels.alignment_errors(i, *end, face)
        alignment = LEGACY_ALIGNMENT
        if 'final_alignment' in ev:
            alignment = final_alignment(ev)
            row['final_alignment'] = alignment.snapshot()
        checks = dict(accepted=summary['success'] and summary['task']=='dual_arm_turn_and_center',
                      complete=len(q)>indices[-1] and min(np.diff(indices))>0,
                      label_turned=abs(turned['facing_deg'])<45 and turned['visible']>=.7,
                      correct_label=summary['label']['face']==face,
                      home=home_err[0]<1e-8 and home_err[1]<1e-5,
                      pull=evidence['held'] and evidence['pull'] and evidence['turn'],
                      turn_and_handover=(face=='-X' or abs(passive)>60) and all(
                          s['touch_ms'] and not s['other_ms'] for s in strokes.values()),
                      no_simultaneous_contact=not touch.all(axis=1).any(),
                      unpowered=evidence['released'] and not sealed[left:].any(),
                      square=alignment.accepts(dy, yaw_error),
                      clear_return=not sealed[back:].any() and not touch[back:].any())
        if 'suction_recovery' in ev:
            checks['recovery'] = summary.get('suction_recovery') == evidence
        row.update(infeed.describe(i, *start))
        row.update(start_xy_yaw=start.tolist(), end_xy_yaw=end.tolist(), initial_surface=initial,
                   center_error_mm=1000*dy, yaw_error_deg=yaw_error,
                   roller_edge_y_m=float(corners[:,1].max()), min_seals=min_seals, strokes=strokes,
                   checks={k:bool(v) for k,v in checks.items()}, powered_deg=float(powered),
                   passive_deg=float(passive), duration_s=(len(q)-1)*.001,
                   home_error_rad=home_err.tolist(), passed=all(checks.values()))
        return row, q[::100,-7:-5].copy()


def distribution(rows, *, legacy=False):
    p = np.asarray([r['start_xy_yaw'] for r in rows])
    span = np.ptp(p, axis=0)
    rollers = [x['index'] for x in rows if x['initial_surface']=='roller']
    unique = len(np.unique(np.rint(p[:,:2]*1000), axis=0))
    out = dict(unique_xy_mm=unique, x_span_mm=round(float(span[0])*1000,2),
               y_span_mm=round(float(span[1])*1000,2), yaw_span_deg=round(float(span[2]),3),
               roller_only=rollers, seam_y_m=SEAM)
    if legacy:
        return dict(out, layout='legacy', passed=bool(len(rows)==unique==9 and span[0]>=.020
                    and span[1]>=.110 and len(rollers)>=2 and np.max(p[:,1])<SEAM))
    # Recompute from saved qpos and measured footprints. Never trust the sampler.
    info = [infeed.describe(r['index'], *r['start_xy_yaw']) for r in rows]
    bounds = np.array([r['front_endpoints_mm'] for r in info])
    angles = np.array([r['tilt_deg'] for r in info])
    counts = {name: sum(r['orientation']==name for r in info)
              for name in ('straight','clockwise','counterclockwise')}
    panels = {face:[r['index'] for r in rows if r['label_face']==face]
              for face in labels.panels.NORMAL}
    checks = dict(nine_positions=len(rows)==unique==9, within_band=abs(bounds).max()<=300.000001,
                  both_sides=bounds.mean(axis=1).min() < 0 < bounds.mean(axis=1).max(),
                  yaw_limit=abs(angles).max()<=30.000001,
                  three_orientations=all(n==3 for n in counts.values()),
                  four_faces=all(panels.values()))
    return dict(out, layout='seam_band', band_mm=300, angle_limit_deg=30, groups=counts,
                min_endpoint_mm=float(bounds.min()), max_endpoint_mm=float(bounds.max()),
                min_tilt_deg=float(angles.min()), max_tilt_deg=float(angles.max()),
                panel_slots=panels, checks={k:bool(v) for k,v in checks.items()},
                passed=all(checks.values()))


def reference_checks(rows, summaries):
    """Expose differences from turn_box's one-carton diverse benchmark."""
    yaw_span = float(np.ptp([r['start_xy_yaw'][2] % 180 for r in rows]))
    pairs = sorted({(s['grip_face'],s['label_face']) for s in summaries})
    outward = max(s['max_outward_mm'] for s in summaries)
    return dict(yaw_mod180_span_deg=yaw_span, yaw_at_least_65=yaw_span>=65,
                grip_label_pairs=pairs, at_least_six_pairs=len(pairs)>=6,
                max_outward_mm=outward, outward_at_most_0_05_mm=outward<=.05)


def plot(items, dist, dest):
    im = Image.new('RGB', (1920,1056), '#0e171f')
    draw = ImageDraw.Draw(im)
    white,muted,mint,orange = '#fafafa','#afbecb','#68e2c2','#ffbf70'
    def text(x,y,value,size=22,weight=500,ink=white):
        draw.text((x,y),value,font=font(size,weight),fill=ink,anchor='lm')
    text(32,42,'苏州 K200    /    九箱初始落点与箱心轨迹',34,600)
    text(32,91,f"箱心跨度    X {dist['x_span_mm']:.1f} mm      Y {dist['y_span_mm']:.1f} mm"
         f"             {len(dist['roller_only'])} 只整箱位于滚筒",23,500,muted)
    text(1080,90,'起始箱体',21,600,orange)
    text(1203,90,'箱心路径与终点',21,600,mint)
    text(1422,90,'左侧钢桌    /    右侧滚筒    /    下方机器人',21,500,muted)
    for k,(row,path) in enumerate(items):
        i=k+1
        x0,y0=24+630*(k%3),132+304*(k//3)
        draw.rounded_rectangle((x0,y0,x0+610,y0+283),12,fill='#18242e')
        x,y,yaw=row['start_xy_yaw']
        text(x0+18,y0+29,f'{i:02d}   '+BOXES[k][1],23,600)
        zone = {'roller':'整箱在滚筒','steel':'整箱在钢桌','straddling':'跨接缝'}[row['initial_surface']]
        text(x0+466,y0+29,zone,20,500,mint if zone=='整箱在滚筒' else muted)
        scale=562/(DECK_LENGTH+LINE_LENGTH)
        def xy(p):
            return (x0+24+scale*(SEAM+DECK_LENGTH-p[1]), y0+62+scale*(NEAR+DEPTH-p[0]))
        top,left=NEAR+DEPTH,SEAM+DECK_LENGTH
        draw.rectangle([xy((top,left)),xy((NEAR,SEAM))],fill='#455664')
        draw.rectangle([xy((top,SEAM)),xy((NEAR,SEAM-LINE_LENGTH))],fill='#293a48')
        for pos in np.arange(SEAM-.025, SEAM-LINE_LENGTH,-.062):
            draw.line([xy((top,pos)),xy((NEAR,pos))],fill='#405665',width=6)
        draw.line([xy((top,SEAM)),xy((NEAR,SEAM))], fill='#eff5ff', width=2)
        for phase,color in (('start_xy_yaw',orange),('end_xy_yaw',mint)):
            points=[xy(v) for v in footprint(i,row[phase])]
            draw.polygon(points,outline=color,width=3)
        draw.line([xy(p) for p in path],mint,width=3)
        for point,color in ((path[0],orange),(path[-1],mint)):
            u,v=xy(point)
            draw.ellipse((u-6,v-6,u+6,v+6),fill=color)
        text(x0+24,y0+254,f'初始 X {x*1000:.1f} mm      Y {y*1000:.1f} mm      偏航 {yaw:.1f}°',20,500,muted)
    im.save(dest)


def preview(folder, seed):
    """Use the same sampler and label projections as the full rollout."""
    items = []
    for i, face in enumerate(turns.FACES, 1):
        plan = infeed.sample(i, seed)
        pose = [plan.x, plan.y, plan.phi]
        corners = footprint(i, pose)[:, 1]
        surface = ('roller' if corners.max() <= SEAM else
                   'steel' if corners.min() >= SEAM else 'straddling')
        row = dict(index=i, id=assets.IDS[i-1], start_xy_yaw=pose,
                   initial_surface=surface, label_face=face,
                   **infeed.describe(i, *pose))
        items.append((row, []))
    rows = [row for row, _ in items]
    dist = distribution(rows)
    if not dist['passed']:
        raise ValueError(dist['checks'])
    folder.mkdir(parents=True)
    (folder/'layout.json').write_text(json.dumps(
        dict(seed=seed, distribution=dist, episodes=rows), indent=2, allow_nan=False)+'\n')
    from .position_plot import draw_layout
    draw_layout(items, folder/'positions.png')
    print('Layout only', folder/'positions.png')


def main(folder):
    items = [audit(i,folder/f'{i:02d}') for i in range(1,10)]
    rows = [pair[0] for pair in items]
    legacy = load(folder/'batch.json').get('layout','legacy')=='legacy'
    dist = distribution(rows, legacy=legacy)
    passed = all(r['passed'] for r in rows) and dist['passed']
    summaries = [load(folder/f'{i:02d}'/'summary.json') for i in range(1,10)]
    report = dict(passed=passed, distribution=dist, episodes=rows,
                  task='rgbd9', diverse_comparison=reference_checks(rows,summaries))
    (folder/'sequence.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if legacy:
        plot(items,dist,folder/'positions.png')
    else:
        from .position_plot import draw_layout
        draw_layout(items,folder/'positions.png')
    print(dist)
    if not passed:
        raise ValueError([(r['index'],r['checks']) for r in rows if not r['passed']])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=FULL)
    main(parser.parse_args().folder)
