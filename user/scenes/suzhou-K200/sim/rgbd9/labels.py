"""Verify real waybills printed in the nine RGB-D scans, in the head camera.

Run from sim with ../.venv/bin/python -m rgbd9.labels after a full rollout.
Keep the original +Y layout for older batches. Other assignments relocate
the scan's waybill within its UV atlas. The physical geometry stays fixed.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from build import TABLE
from capture23.registration import sensor
from onboard import pose
from preferences import final_alignment
from turn_box import vision
from . import assets, panels
from .panels import normal

OUT = assets.SIM / 'results/rgbd9-band'
FLIP = frozenset((1, 3, 4, 6, 8))
# A single real printed adhesive label per carton. TL, TR, BR, BL in pixels
# of the 3600 x 2400 GLB base-color image. No overlay or generated sticker.
QUADS = (
    ((465, 615), (677, 616), (679, 833), (465, 834)),
    ((3296, 169), (3455, 176), (3445, 333), (3286, 324)),
    ((529, 414), (694, 420), (686, 582), (523, 575)),
    ((289, 400), (525, 397), (527, 590), (290, 594)),
    ((2623, 326), (2830, 318), (2836, 483), (2629, 491)),
    ((533, 242), (690, 212), (718, 367), (562, 397)),
    ((2854, 386), (3088, 405), (3070, 631), (2834, 614)),
    ((462, 332), (645, 335), (642, 513), (460, 511)),
    ((2643, 122), (2834, 124), (2834, 270), (2643, 270)),
)


@lru_cache(maxsize=36)
def quad(i, face='+Y'):
    return panels.destination(_mesh(i, face), face, QUADS[i-1])


def info(i, face='+Y'):
    item = dict(code='scan-'+assets.IDS[i-1], source='scan', face=face,
                source_face='-Y' if i in FLIP else '+Y',
                visual_yaw_deg=180 if i in FLIP else 0,
                atlas_quad_px=quad(i, face).tolist())
    if face != '+Y':
        item.update(source_atlas_quad_px=np.asarray(QUADS[i-1]).tolist(), relocated=True)
    return item


def apply(root, i, face='+Y'):
    """Set the panel before compiling MJCF so both sensor streams see it."""
    geom = root.find(".//geom[@name='carton_visual']")
    if geom.get('mesh') != 'carton_shell':
        raise ValueError('Expected the measured carton shell')
    geom.set('quat', '0 0 0 1' if i in FLIP else '1 0 0 0')
    panels.install(root, i, face, QUADS[i-1], quad(i, face))
    return root


def _mesh(i, face='+Y'):
    normal(face)
    return _scan(i)


@lru_cache(maxsize=9)
def _scan(i):
    with (assets.folder(i) / 'shell.msh').open('rb') as f:
        nv, nn, nt, nf = np.fromfile(f, '<i4', 4)
        v = np.fromfile(f, '<f4', nv*3).reshape(-1, 3).astype(float)
        f.seek(int(nn)*12, 1)
        uv = np.fromfile(f, '<f4', nt*2).reshape(-1, 2) * [3600., 2400.]
        tri = np.fromfile(f, '<i4', nf*3).reshape(-1, 3)
    if i in FLIP:
        v[:, :2] *= -1.
    return v, uv, tri


def _center(T, v):
    u = vision.project(T, v)[:, 0]
    return float((u.max()+u.min())/2)


@lru_cache(maxsize=256)
def center_y(i, x=1.36, yaw=90., face='+Y'):
    """Target y in metres which centres the full projected silhouette."""
    t = np.eye(4)
    t[:3, 3], t[:3, :3] = sensor('head')
    points = Rotation.from_euler('z', yaw, degrees=True).apply(_mesh(i, face)[0])
    z = TABLE + assets.half(i)[2]
    return brentq(lambda y: _center(t, points+[x, y, z])-319.5, .43, .54)


def alignment_errors(i, x, y, yaw, face):
    """World Y residual (m) at the observed orientation and signed yaw error (deg)."""
    return float(y-center_y(i, x, yaw, face)), float((yaw-panels.YAW[face]+180.)%360.-180.)


def _surface(i, points_uv):
    """Barycentrically interpolate each annotation on the actual GLB triangles."""
    v, uv, tri = _mesh(i)
    face = uv[tri]
    lo, hi = face.min(axis=1), face.max(axis=1)
    xyz = []
    for point in points_uv:
        idx = np.flatnonzero(np.all((lo <= point) & (point <= hi), axis=1))
        for j in idx:
            a, b, c = face[j]
            ab = np.stack([b-a, c-a], axis=1)
            if abs(np.linalg.det(ab)) < 1e-9:
                continue
            u, w = np.linalg.solve(ab, point-a)
            weights = np.array([1-u-w, u, w])
            if weights.min() >= -1e-7:
                xyz.append(weights @ v[tri[j]])
                break
        else:
            raise ValueError(f'Carton {i} has no triangle at atlas pixel {point}')
    return np.array(xyz)


@lru_cache(maxsize=36)
def points(i, face='+Y'):
    p = np.float32(quad(i, face))
    H = cv2.getPerspectiveTransform(np.float32([[0,0], [1,0], [1,1], [0,1]]), p)
    uv = np.stack(np.meshgrid(np.linspace(.1,.9,7), np.linspace(.12,.88,5)), axis=-1)
    interior = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2)
    xyz = _surface(i, np.vstack([p, interior]))
    if np.max(abs(xyz @ normal(face)-assets.half(i) @ np.abs(normal(face)))) > .009:
        raise ValueError(f'Carton {i} annotation is off the {face} panel')
    return xyz


def visibility(m, d, world_xyz):
    """Test the 7x5 inset grid against the visible shell and the complete robot."""
    group = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    eye = pose(d, 'head')[:3, 3]
    shell = m.geom('carton_visual').id
    visible = 0
    for point in world_xyz:
        distance = np.linalg.norm(point-eye)
        ray = (point-eye)/distance
        t = mj.mj_ray(m, d, eye+.055*ray, ray, group, True, -1, hit)
        # On the back side even a wrong face can hit the same geom first.
        visible += int(hit[0] == shell and abs(t+.055-distance) < .001)
    return visible / len(world_xyz)


def _rect(gray, corners):
    dst = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], np.float32)
    mat = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return cv2.warpPerspective(gray, mat, (32, 32))


@lru_cache(maxsize=9)
def _reference(i):
    gray = cv2.imread(str(assets.folder(i)/'rgb.png'), cv2.IMREAD_GRAYSCALE)
    # Match fine print to the approximate bandwidth of the in-frame labels.
    gray = cv2.GaussianBlur(gray, (0, 0), 5.5)
    return _rect(gray, QUADS[i-1])


def _accepted(row, events):
    # Preserve the image-space gate when verifying a pre-tolerance archive.
    # The angle to the camera ray also varies with the carton's position.
    if events is not None and 'final_alignment' not in events:
        aligned = abs(row['facing_deg']) < 1 and abs(row['center_error_px']) < 2
    else:
        aligned = final_alignment(events).accepts(row['center_error_mm']/1000, row['yaw_error_deg'])
    return bool(aligned and row['in_frame'] and row['visible'] >= .7 and row['label_area_px2'] >= 200
                and row['paper'] >= .20 and row['contrast'] >= 20 and row['ncc'] >= .70)


def measure(i, m, d, rgb, face='+Y', *, events=None):
    """Use the RGB crop, visible surface and true silhouette from this state."""
    t = pose(d, 'head')
    silhouette = vision.project(t, vision.world(d, _mesh(i, face)[0]))
    low, high = silhouette.min(axis=0), silhouette.max(axis=0)
    center = float(.5*(low[0]+high[0]))
    xyz = vision.world(d, points(i, face))
    uv = vision.project(t, xyz[:4])
    facing = vision.facing(d, {'normal': normal(face)})
    visible = visibility(m, d, xyz[4:])
    area = cv2.contourArea(np.float32(uv))
    in_frame = np.all((uv >= [0, 0]) & (uv <= [639, 479]))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    live = _rect(gray, uv)
    ref = _reference(i)
    score = float(cv2.matchTemplate(live, ref[3:-3, 3:-3], cv2.TM_CCOEFF_NORMED)[2:5, 2:5].max())
    # The scans contain the actual recorded exposure, including markedly
    # darker paper. Check local paper/cardboard separation as well as print.
    patch = _rect(rgb, uv)[3:-3, 3:-3]
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 1)
    kernel = np.ones((5, 5), np.uint8)
    ring = cv2.dilate(mask, kernel, iterations=3) > cv2.dilate(mask, kernel)
    nearby = float(np.median(gray[ring])) if ring.any() else 255.
    paper = float(np.mean((patch.min(2) > nearby+15.) & (np.ptp(patch, axis=2) < 34)))
    _, contrast = vision.appearance(rgb, uv)
    box = d.body('carton')
    yaw = float(np.degrees(np.arctan2(box.xmat[3], box.xmat[0])))
    dy, da = alignment_errors(i, *box.xpos[:2], yaw, face)
    row = dict(facing_deg=float(facing), center_x_px=center, center_error_px=center-319.5,
               center_error_mm=1000*dy, yaw_deg=yaw, yaw_error_deg=da,
               box_xyxy_px=np.r_[low, high].tolist(), label_quad_px=uv.tolist(),
               label_area_px2=area, in_frame=bool(in_frame),
               visible=visible, paper=paper, contrast=contrast, ncc=score)
    row['accepted'] = _accepted(row, events)
    return row


def verified(report, summary, *, video=False):
    """Check cached image evidence against the episode's own acceptance criteria."""
    ev = summary['events']
    samples = report['rows']
    return (report.get('final_alignment') == ev.get('final_alignment')
            and report['index'] == summary['scan']['index']
            and report['target'] == summary['label']
            and report['target']['face'] == summary['label_face']
            and report['evidence'] == ('head.mp4' if video else 'simulated_head')
            and report['lock_tick'] == ev['lock_i']
            and report['return_start_tick'] == ev['return_start_i']
            and report['passed'] and report['accepted_frames'] == len(samples) == 6
            and all(r['accepted'] and _accepted(r, ev) for r in samples))


def _video_frames(folder, q, lock):
    """Decode consecutive frames from the saved head camera, on its own clock."""
    with np.load(folder/'observations.npz', allow_pickle=False) as obs:
        ticks = obs['tick']
        np.testing.assert_array_equal(q[ticks], obs['qpos'])
        np.testing.assert_array_equal(ticks, np.arange(len(ticks))*1000//30)
    m = mj.MjModel.from_xml_path(str(folder/'scene.xml'))
    d = mj.MjData(m)
    end = int(np.searchsorted(ticks, lock, side='right')) - 1
    cap = cv2.VideoCapture(str(folder/'head.mp4'))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(ticks):
            raise ValueError(f'Invalid head stream length in {folder}')
        for k in (end, len(ticks)-1):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, k-2):
                raise RuntimeError('Head stream seek failed')
            for frame in range(k-2, k+1):
                ok, bgr = cap.read()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame+1:
                    raise RuntimeError(f'Could not decode frame {frame} in {folder}')
                tick = int(ticks[frame])
                d.qpos[:] = q[tick]
                mj.mj_forward(m, d)
                yield m, d, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tick, frame
    finally:
        cap.release()


def _state_frames(folder, q, lock):
    """Independent 25 Hz verification samples before retraction and at rest."""
    from .render import ScanCamera
    # Include neighbours for motion blur, throughout the exposure history.
    ticks = np.r_[np.arange(lock % 40, len(q)-121, 40), np.arange(len(q)-121, len(q), 40)]
    cam = ScanCamera(q[ticks], folder/'scene.xml', backend='embree')
    for k in (int(np.searchsorted(ticks, lock)), len(ticks)-1):
        for frame in range(k-2, k+1):
            rgb, _ = cam.image(frame)
            yield cam.m, cam.d, rgb, int(ticks[frame]), None


def _check_model(i, m, face='+Y'):
    """Ensure the archived visual shell and UVs match the measured frame."""
    g = m.geom('carton_visual')
    mesh = m.mesh('carton_shell').id
    v, uv, _ = _mesh(i, face)
    n, t = m.mesh_vertadr[mesh], m.mesh_texcoordadr[mesh]
    actual = Rotation.from_quat(np.roll(g.quat, -1)).apply(m.mesh_vert[n:n+len(v)]) + g.pos
    np.testing.assert_allclose(actual, v, atol=1e-7)
    np.testing.assert_allclose(m.mesh_texcoord[t:t+len(uv)], uv/[3600., 2400.], atol=1e-7)
    np.testing.assert_allclose(m.geom('carton_collision').size, assets.half(i), atol=1e-8)


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def verify(i, base=OUT, video=False, *, folder=None):
    """Check alignment before the return command and after the arms go home."""
    folder = Path(base)/f'{i:02d}' if folder is None else Path(folder)
    summary = json.loads((folder/'summary.json').read_text())
    face = summary.get('label_face', '+Y')
    ev = summary['events']
    lock, back = int(ev['lock_i']), int(ev['return_start_i'])
    with np.load(folder/'trajectory.npz', allow_pickle=False) as a:
        q = a['qpos']
        np.testing.assert_allclose(a['time'], np.arange(len(q))*.001, atol=1e-7)
    if not 120 <= lock < back < len(q)-121:
        raise ValueError(f'Invalid event clock in {folder}')
    frames = _video_frames if video else _state_frames
    rows = []
    for j, (m, d, rgb, tick, frame) in enumerate(frames(folder, q, lock)):
        if j == 0:
            _check_model(i, m, face)
        np.testing.assert_array_equal(q[tick], d.qpos)
        row = measure(i, m, d, rgb, face, events=ev)
        row.update(tick=tick, video_frame=frame, phase='pre_return' if j < 3 else 'home')
        rows.append(row)
    if len(rows) != 6 or rows[2]['tick'] > lock or rows[3]['tick'] < back:
        raise ValueError(f'Missing verification samples in {folder}')
    final = {k: rows[-1][k] for k in ('facing_deg', 'center_error_px', 'center_error_mm',
                                       'yaw_deg', 'yaw_error_deg')}
    report = dict(index=i, target=info(i, face), evidence='head.mp4' if video else 'simulated_head',
                  fps=30 if video else 25, lock_tick=lock, return_start_tick=back,
                  rows=rows, final=final, accepted_frames=sum(r['accepted'] for r in rows),
                  passed=all(r['accepted'] for r in rows))
    if 'final_alignment' in ev:
        report['final_alignment'] = final_alignment(ev).snapshot()
    suffix = '-video' if video else ''
    _write(folder/f'label{suffix}.json', report)
    print(f"{i:02d} {report['accepted_frames']}/6   {final['facing_deg']:+.3f}°   "
          f"{final['center_error_px']:+.3f} px   min NCC {min(r['ncc'] for r in rows):.3f}",
          flush=True)
    return report, rgb


def proof(items, path):
    """A separate annotated detail sheet. The delivered videos stay clean."""
    from PIL import Image, ImageDraw
    from rollout.review import text
    from .mosaic import BOXES, INK, WHITE, MUTED, MINT
    image = Image.new('RGB', (1572, 1008), INK)
    pen = ImageDraw.Draw(image)
    text(pen, 18, 34, '主相机  /  回位后面单复核', 28, 650, WHITE)
    text(pen, 1552, 34, '绿框标出扫描面单  ·  右侧为主相机局部放大', 20, 500, MUTED, 'rm')
    for i, (report, rgb) in enumerate(items):
        x, y = 16+(i%3)*520, 70+(i//3)*312
        row = report['rows'][-1]
        text(pen, x, y+13, f'{i+1:02d}', 23, 670, MINT, latin=True)
        text(pen, x+40, y+12, BOXES[i][1], 21, 590, WHITE)
        text(pen, x+497, y+12, f"{row['tick']/1000:.2f} s", 18, 500, MUTED, 'rm', True)
        panel = Image.fromarray(rgb)
        pts = np.asarray(row['label_quad_px'])
        cx, cy = np.rint(pts.mean(axis=0)).astype(int)
        crop = panel.crop((cx-24, cy-24, cx+24, cy+24))
        enlarged = crop.resize((138, 138), Image.Resampling.BICUBIC)
        image.paste(enlarged, (x+362, y+36))
        poly = pts + (pts-pts.mean(axis=0))*.17
        g = ImageDraw.Draw(panel)
        g.line(list(map(tuple, np.vstack((poly, poly[:1])))), fill=MINT, width=2)
        x0, y0, x1, y1 = row['box_xyxy_px']
        half = max((x1-x0+32)/350, (y1-y0+32)/244, .78)
        cx, cy = (x0+x1)/2, (y0+y1)/2
        roi = panel.crop((cx-175*half, cy-122*half, cx+175*half, cy+122*half))
        image.paste(roi.resize((350, 244), Image.Resampling.BICUBIC), (x, y+36))
        for j, line in enumerate((f"{report['target']['face']}   {row['facing_deg']:+.2f}°",
                                  f"箱心  {row['center_error_px']:+.2f} px",
                                  f"可见  {row['visible']:.0%}")):
            text(pen, x+363, y+198+j*31, line, 17, 500, MUTED)
    image.save(path, quality=96, subsampling=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', nargs='+', type=int, choices=range(1, 10), default=range(1, 10))
    p.add_argument('--folder', type=Path, default=OUT)
    p.add_argument('--video', action='store_true', help='Check the actual encoded head camera')
    args = p.parse_args()
    cv2.setNumThreads(1)
    items = [verify(i, args.folder, args.video) for i in args.only]
    passed = all(r['passed'] for r, _ in items)
    if list(args.only) == list(range(1,10)):
        suffix = '-video' if args.video else ''
        _write(args.folder/f'labels{suffix}.json', dict(passed=passed, episodes=[r for r,_ in items]))
        proof(items, args.folder/f'labels{suffix}.jpg')
    if not passed:
        raise SystemExit('One or more label checks failed')


if __name__ == '__main__':
    main()
