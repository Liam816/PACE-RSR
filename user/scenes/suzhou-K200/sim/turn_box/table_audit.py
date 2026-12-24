"""Independent per-tick deck audit for an archived K200 batch.

Run from sim with python -m turn_box.table_audit results/table9.
Only the archived model and qpos determine the margins. This module does not
import the controller, task dimensions, or the original pass/fail checks.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from fonts import font


EDGES = ('-X', '-Y', '+X', '+Y')
EDGE_CN = ('近沿', '右沿', '远沿', '左沿')
SIGNS = np.array(list(product((-1., 1.), repeat=3)))


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1)).as_matrix()


def geometry(m):
    """Return fixed deck axes and both carton shapes in body coordinates."""
    deck = m.geom('table_surface')
    box = m.geom('carton_collision')
    if any(m.geom_type[g.id] != mj.mjtGeom.mjGEOM_BOX for g in (deck, box)):
        raise ValueError('The physical deck and carton must be boxes')
    if m.body_weldid[m.geom_bodyid[deck.id]] != 0:
        raise ValueError('Expected a fixed deck')
    d = mj.MjData(m)
    mj.mj_fwdKinematics(m, d)
    # The table mesh's local length runs along world -Y in these archives.
    # Keep the actual deck axes but order and orient them toward robot +X,+Y.
    basis = d.geom_xmat[deck.id].reshape(3, 3)
    order = np.argmax(abs(basis), axis=1)
    if sorted(order) != [0, 1, 2] or abs(basis[2, 2]) < .999999:
        raise ValueError('Expected a horizontal rectangular support')
    basis = basis[:, order]
    basis *= np.sign(np.diag(basis))
    center = d.geom_xpos[deck.id].copy()
    half = deck.size[order]
    body = m.geom_bodyid[box.id]
    joint = m.body_jntadr[body]
    if joint < 0 or m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError('Expected a free carton')
    corners = (SIGNS*box.size) @ rotation(box.quat).T + box.pos
    clouds, parts = [], {}
    for g in np.flatnonzero(m.geom_bodyid == body):
        if g == box.id or m.geom_group[g] != 1:
            continue
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError(f'Unsupported visible carton part {m.geom(g).name}')
        mesh = m.geom_dataid[g]
        first, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        # MuJoCo recentres and reorients meshes on compilation. Its compiled
        # geom transform must be applied even for geoms with no XML pose.
        v = m.mesh_vert[first:first+count] @ rotation(m.geom_quat[g]).T + m.geom_pos[g]
        clouds.append(v)
        parts[m.geom(g).name] = int(count)
    if not clouds:
        raise ValueError('No visible carton meshes')
    vertices = np.vstack(clouds)
    # All four half-space distances are linear in the vertex coordinates.
    # A 3D convex hull preserves their extrema exactly, including on a tilt.
    hull = vertices[ConvexHull(vertices).vertices]
    meta = dict(center_m=center.tolist(), axes_world=basis.T.tolist(),
                half_size_m=half.tolist(), collision_half_size_m=box.size.tolist(),
                collision_corners_local_m=corners.tolist(), mesh_vertices=parts,
                hull_vertices=len(hull), visual_min_local_m=vertices.min(0).tolist(),
                visual_max_local_m=vertices.max(0).tolist())
    return m.jnt_qposadr[joint], center, basis, half, corners, hull, meta


def margins(c, R, points, half):
    """Signed distance to each of the four boundaries, in millimetres."""
    result = np.empty((len(c), 4))
    for i in range(0, len(c), 512):
        sl = slice(i, i+512)
        xy = R[sl, :2] @ points.T
        result[sl, :2] = half[:2] + c[sl, :2] + xy.min(axis=2)
        result[sl, 2:] = half[:2] - c[sl, :2] - xy.max(axis=2)
    return result*1000.


def report(dist, dt):
    tick, side = map(int, np.unravel_index(dist.argmin(), dist.shape))
    minimum = float(dist[tick, side])
    outside = (dist < 0).any(axis=1)
    starts, stops = np.flatnonzero(np.diff(np.r_[False, outside, False])).reshape(-1, 2).T
    return dict(inside=minimum >= 0., minimum_mm=minimum, peak_overhang_mm=max(0., -minimum),
                tick=tick, time_s=tick*dt, edge=EDGES[side],
                minimum_by_edge_mm=dict(zip(EDGES, dist.min(0).tolist())),
                final_by_edge_mm=dict(zip(EDGES, dist[-1].tolist())),
                outside_samples=int(outside.sum()),
                outside_tick_ranges_inclusive=[[int(a), int(b)-1] for a,b in zip(starts,stops)])


def inspect(slot):
    m = mj.MjModel.from_xml_path(str(slot/'scene.xml'))
    idx, origin, axes, half, corners, hull, meta = geometry(m)
    dt = float(m.opt.timestep)
    with np.load(slot/'trajectory.npz', allow_pickle=False) as a:
        states = a['qpos']
        if states.ndim != 2 or not len(states) or states.shape[1] != m.nq:
            raise ValueError(f'Invalid qpos shape {states.shape}')
        q = states[:, idx:idx+7].copy()
        del states
        if 'time' in a:
            np.testing.assert_allclose(a['time'], dt*np.arange(len(q)), atol=1e-8, rtol=0)
        supported = a['supported'].astype(bool) if 'supported' in a else None
    if not np.isfinite(q).all():
        raise ValueError('Non-finite carton pose')
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:], axis=1), 1., atol=1e-6, rtol=0)
    c = (q[:, :3]-origin) @ axes
    R = axes.T @ rotation(q[:, 3:])
    physical = margins(c, R, corners, half)
    # Exact broad phase. If a vertex is farther inside the horizontal hull
    # than (height span * tan(max tilt)), some boundary point beats it along
    # every tested direction, even at the most favourable vertical offset.
    # Fall back to the complete 3D hull for a highly tilted carton.
    z = abs(R[:, :2, 2]).max()
    candidates = hull
    if z < .1:
        inset = np.ptp(hull[:, 2])*z/np.sqrt(1.-z*z)
        edges = ConvexHull(hull[:, :2]).equations
        slack = -(hull[:, :2] @ edges[:, :2].T + edges[:, 2]).max(axis=1)
        candidates = hull[slack <= inset+1e-10]
    meta['support_candidates'] = len(candidates)
    visible = margins(c, R, candidates, half)
    both = np.minimum(physical, visible)
    combined = report(both, dt)
    i, edge = combined['tick'], EDGES.index(combined['edge'])
    shape = 'collision' if physical[i, edge] <= visible[i, edge] else 'visual'
    pts = corners if shape == 'collision' else hull
    coords = pts @ R[i].T + c[i]
    v = int(np.argmin(coords[:, edge%2]*(1 if edge < 2 else -1)))
    combined.update(limiting_geometry=shape, pose_xyz_wxyz=q[i].tolist(),
                    point_world_m=(origin + axes @ coords[v]).tolist())
    # Geometric separation and the logged contact bit are separate diagnostics.
    # Neither decides whether a projected footprint extends past a table edge.
    gap = 1000.*(c[:, 2] + (R[:, 2] @ corners.T).min(axis=1) - half[2])
    vertical = dict(max_bottom_gap_mm=float(gap.max()), tick=int(gap.argmax()),
                    min_bottom_gap_mm=float(gap.min()), final_bottom_gap_mm=float(gap[-1]))
    if supported is not None:
        if supported.shape != (len(q),):
            raise ValueError('Invalid supported array')
        vertical.update(no_logged_contact_samples=int((~supported).sum()),
                        final_logged_contact=bool(supported[-1]))
    row = dict(slot=slot.name, samples=len(q), step_s=dt, duration_s=(len(q)-1)*dt,
               geometry=meta, collision=report(physical, dt), visual=report(visible, dt),
               combined=combined, vertical=vertical,
               largest_visual_extension_beyond_collision_mm=max(0., float((physical-visible).max())))
    return row, both.min(axis=1)


def figure(rows, curves, path):
    """Shared time and millimetre scales. Retain extrema within each pixel."""
    valid = [r for r in rows if 'combined' in r]
    n = len(rows)
    cols = min(3, n)
    w, cell, gap = 1740, 342, 20
    h = 204 + ((n+cols-1)//cols)*(cell+gap) + 66
    scale = 2
    image = Image.new('RGB', (w*scale,h*scale), '#eff3f6')
    pen = ImageDraw.Draw(image)
    ink, muted, blue, red = '#152b3d', '#52697b', '#06736f', '#bd4028'

    def txt(x,y,s,size=19,color=ink,weight=500,anchor='lm'):
        pen.text((round(x*scale),round(y*scale)),s,font=font(size*scale,weight),
                 fill=color,anchor=anchor)

    def box(x,y,r,b,color,radius=0):
        pen.rounded_rectangle(tuple(round(v*scale) for v in (x,y,r,b)),
                              radius=radius*scale,fill=color)

    def line(points,color,width=1):
        pen.line([(round(x*scale),round(y*scale)) for x,y in points],color,
                 width=round(width*scale),joint='curve')

    ok = sum(r['combined']['inside'] for r in valid)
    count = sum(r['samples'] for r in valid)
    txt(36,43,'K200    /    轨迹复核',20,muted,600)
    txt(36,99,'箱体到最近桌沿的余量',42,ink,600)
    txt(w-36,96,f'{ok} / {n}  条全程未悬出',34,blue if ok==n else red,600,'rm')
    txt(36,156,f'逐步检查 {count:,} 个位姿    ·    碰撞箱八角与渲染网格均计入    ·    取四边最小值',21,muted)
    txt(w-36,156,'纵轴为余量（mm）     横轴为时间（s）',20,muted,500,'rm')
    end = max(1., max((r['duration_s'] for r in valid),default=1.))
    dx = next((x for x in (1,2,5,10,15,20,25,30,45,60,120) if 5*x>=end),np.ceil(end/5))
    stop = dx*np.ceil(end/dx)
    low = min(0., min((a.min() for a in curves if a is not None),default=0.))
    high = max(5., max((a.max() for a in curves if a is not None),default=0.))
    step = next((x for x in (2,5,10,20,25,40,50,75,100,150,200,250,500)
                 if np.ceil(high/x)-np.floor(low/x)<=5),np.ceil((high-low)/4))
    lower, upper = step*np.floor(low/step), step*np.ceil(high/step)
    width = (w-72-gap*(cols-1))/cols
    for k,(row,curve) in enumerate(zip(rows,curves)):
        x = 36 + (k%cols)*(width+gap)
        y = 192 + (k//cols)*(cell+gap)
        box(x,y,x+width,y+cell,'white',17)
        txt(x+22,y+34,'轨迹  '+row['slot'],24,ink,600)
        if curve is None:
            txt(x+22,y+106,'记录缺失或无效，详见核验报告',21,red)
            continue
        info = row['combined']
        status = blue if info['inside'] else red
        label = '最小余量' if info['inside'] else '最大悬出'
        txt(x+width-21,y+34,f"{label}  {abs(info['minimum_mm']):.2f} mm",24,status,600,'rm')
        side = EDGE_CN[EDGES.index(info['edge'])]
        shape = '碰撞箱' if info['limiting_geometry']=='collision' else '渲染网格'
        txt(x+22,y+74,f"{info['time_s']:.3f} s    ·    {side}   {info['edge']}    ·    {shape}",18,muted)
        left, right, top, bottom = x+66,x+width-24,y+113,y+296
        def Y(v):
            return bottom-(v-lower)*(bottom-top)/(upper-lower)
        if lower<0:
            box(left,Y(0),right,bottom,'#fff3ef')
        for level in np.arange(lower,upper+.1*step,step):
            sy=Y(level)
            line([(left,sy),(right,sy)],'#8799a5' if level==0 else '#dfe6ea')
            txt(left-9,sy,f'{level:.0f}',16,muted,500,'rm')
        for tick in np.arange(0,stop+.1*dx,dx):
            sx = left + tick*(right-left)/stop
            txt(sx,bottom+22,f'{tick:.0f}',16,muted,500,'mm')
        # Plot both the minimum and maximum in each bin in chronological order.
        pixel = np.arange(len(curve))*row['step_s']*(right-left)/stop
        edges = np.r_[0, np.flatnonzero(np.diff(pixel.astype(int)))+1, len(curve)]
        ids = [0]
        for a,b in zip(edges,edges[1:]):
            sub = curve[a:b]
            ids.extend(sorted((a+sub.argmin(),a+sub.argmax())))
        ids.append(len(curve)-1)
        points = list(zip(left+pixel[ids],Y(curve[ids])))
        line(points,blue,2.5)
        if lower<0:
            for p1,p2 in zip(points,points[1:]):
                if max(p1[1],p2[1])>Y(0):
                    line([p1,p2],red,2.5)
        i = info['tick']
        cx,cy = left+pixel[i],Y(curve[i])
        box(cx-7,cy-7,cx+7,cy+7,'white',7)
        box(cx-5,cy-5,cx+5,cy+5,status,5)
    txt(36,h-40,'正值表示仍在桌内，负值表示悬出。零线对应滚筒与转运台合并支撑面的外沿。',20,muted)
    txt(w-36,h-40,'按记录位姿计算水平投影，垂直接触另列于 JSON。',19,muted,500,'rm')
    image.resize((w,h),Image.Resampling.LANCZOS).save(path)


def audit(folder, output):
    slots = sorted((d for d in folder.iterdir() if d.is_dir() and d.name.isdigit()),
                   key=lambda d:int(d.name))
    if not slots:
        raise ValueError(f'No numbered rollout directories under {folder}')
    rows, curves = [], []
    for slot in slots:
        try:
            row, curve = inspect(slot)
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            row, curve = dict(slot=slot.name,error=f'{type(exc).__name__} {exc}'), None
        rows.append(row)
        curves.append(curve)
        print(slot.name, row.get('error') or f"{row['combined']['minimum_mm']:.4f} mm",
              flush=True)
    valid = [r for r in rows if 'combined' in r]
    ok = sum(r['combined']['inside'] for r in valid)
    summary = dict(batch=folder.name, slots=len(rows), audited=len(valid),
                   samples=sum(r['samples'] for r in valid), inside=ok,
                   all_inside=ok==len(rows),
                   definition='Minimum signed horizontal margin of all eight collision corners '
                              'and all visible carton meshes to the table_surface rectangle. '
                              'Negative values indicate overhang. No time interpolation.',
                   episodes=rows)
    for name in ('collision','visual','combined'):
        if valid:
            worst = min(valid,key=lambda r:r[name]['minimum_mm'])
            summary[name]=dict(worst_slot=worst['slot'], **worst[name])
    output.mkdir(parents=True,exist_ok=True)
    (output/'table-audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,
                                                        allow_nan=False)+'\n',encoding='utf-8')
    figure(rows,curves,output/'table-audit.png')
    return summary


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--output',type=Path,help='Defaults to the input folder')
    cli.add_argument('--require-inside',action='store_true',help='Return nonzero on overhang')
    args = cli.parse_args()
    result = audit(args.folder,args.output or args.folder)
    if result['audited'] != result['slots'] or (args.require_inside and not result['all_inside']):
        raise SystemExit(1)
