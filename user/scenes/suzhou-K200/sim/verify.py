"""Read back the selected K200 model, recorded states, offline viewer and videos."""
import base64
import gzip
import hashlib
import io
import json
import subprocess

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from bellows import check_bellows
from build import (AJ, CJ, SJ, D, DEFORM, RESULTS, SCENE, DT, HOME, FIT, SHOULDER,
                   TABLE, NEAR, SEAM, Z, STROKE, LATERAL, K_CUP, D_CUP, K_SIDE, D_SIDE,
                   VAC_FORCE)
from motion import plan, smooth, VAC_START, VALVE_OFF, VENT, VAC_STOP
from tables import DECK_LENGTH, LINE_LENGTH, DEPTH


def digest(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_assets():
    """Check the frozen inputs even when the original workspace is absent."""
    lock = D/'assets/checksums.json'
    expected = json.loads(lock.read_text(encoding='utf-8'))
    assets = {p.relative_to(D).as_posix() for p in (D/'assets').rglob('*')
              if p.is_file() and p != lock and not p.name.startswith('.')}
    actual = assets | {'robot.urdf', 'calibration.json'}
    if actual != expected.keys():
        raise ValueError(f'Asset inventory mismatch: missing {sorted(expected.keys()-actual)}, '
                         f'unexpected {sorted(actual-expected.keys())}')
    for name, sha256 in expected.items():
        path = D/name
        if path.is_symlink() or not path.resolve().is_relative_to(D) or digest(path) != sha256:
            raise ValueError(f'Asset verification failed: {name}')
    return sorted(expected)


def check_cups(m, d, a, stats):
    tests = json.loads((RESULTS/'cup-tests.json').read_text())
    cups = stats['cups']
    assert tests['mode'] == ('elastic' if DEFORM else 'rigid')
    assert cups['enabled'] == DEFORM and tests['passed'] == 28
    assert tests['slides'] == cups['slides'] == (84 if DEFORM else 0)
    assert np.isclose(tests['stop_mm'], cups['stroke_mm'])
    assert np.isclose(tests['lateral_stop_mm'], cups['radial_stop_mm'])
    assert a['compression'].shape == (len(a['qpos']), 2, 14)
    assert a['lateral'].shape == (*a['compression'].shape, 2)
    assert np.array_equal((a['cup_force'] > 0).sum(2), a['hit'])
    assert np.allclose(a['cup_force'].sum(2), a['load'])
    assert np.array_equal(a['sealed'].any(axis=(1, 2)), a['attached'])
    assert not a['vac_force'][~a['sealed']].any()
    csv = np.loadtxt(RESULTS/'strokes.csv', skiprows=1, delimiter=',')
    assert np.allclose(csv[:, 0], a['time'])
    assert np.array_equal(csv[:, 1:3], a['valves'])
    assert np.array_equal(csv[:, 3:5], a['sealed'].sum(2))
    assert np.max(abs(csv[:, 5:].reshape(-1, 2, 14)-a['compression']*1e3)) <= .000501
    side = np.loadtxt(RESULTS/'lateral.csv', skiprows=1, delimiter=',')
    assert np.allclose(side[:, 0], a['time'])
    assert np.max(abs(side[:, 1:].reshape(-1, 2, 14, 2)-a['lateral']*1e3)) <= .000051
    skin = check_bellows(m)
    names = [f'{s}_{j:02d}' for s in 'LR' for j in range(14)]
    geom_ids = [m.geom('cup_'+k).id for k in names]
    plates = [m.body('suction_'+s).id for s in 'LR']
    if not DEFORM:
        assert not np.any(m.jnt_type == mj.mjtJoint.mjJNT_SLIDE)
        assert np.array_equal(m.geom_bodyid[geom_ids], np.repeat(plates, 14))
        assert np.array_equal(m.eq_obj1id, plates) and np.all(m.eq_type == mj.mjtEq.mjEQ_WELD)
        assert not any(a[key].any() for key in ('compression', 'lateral', 'vac_force'))
        assert tests['max_relative_motion_mm'] < 1e-6
        return skin

    assert [row['cup'] for row in tests['tests']] == names
    assert np.isclose(tests['vent_s'], VENT)
    for row in tests['tests']:
        assert set(row['passive_lateral']) == {'Y', 'Z'}
        assert set(row['sealed_lateral']) == {'+Y', '-Y', '+Z', '-Z'}
        assert np.isclose(row['radial_stop']['radius_mm'], LATERAL*1000)
    joint_ids = np.array([[m.joint(prefix+k).id for prefix in ('spring_', 'shearY_', 'shearZ_')]
                          for k in names])
    ids = np.column_stack((CJ.ravel(), SJ.reshape(-1, 2)))
    assert np.array_equal(m.jnt_qposadr[joint_ids], ids)
    assert np.array_equal(m.jnt_dofadr[joint_ids], ids)
    assert not d.qpos[ids].any()
    assert np.all(m.jnt_type[joint_ids] == mj.mjtJoint.mjJNT_SLIDE)
    assert np.allclose(m.jnt_axis[joint_ids], np.diag([-1., 1., 1.]))
    assert np.allclose(m.jnt_range[joint_ids], [[0, STROKE], [-LATERAL, LATERAL], [-LATERAL, LATERAL]])
    assert np.allclose(m.jnt_stiffness[joint_ids], [K_CUP, K_SIDE, K_SIDE])
    assert np.allclose(m.dof_damping[ids], [D_CUP, D_SIDE, D_SIDE])
    stems = [m.body('stem_'+k).id for k in names]
    lips = [m.body('lip_'+k).id for k in names]
    assert np.array_equal(m.body_parentid[stems], np.repeat(plates, 14))
    assert np.array_equal(m.body_parentid[lips], stems)
    assert np.array_equal(m.jnt_bodyid[joint_ids], np.column_stack((stems, lips, lips)))
    assert np.array_equal(m.geom_bodyid[geom_ids], lips)
    assert np.array_equal(m.eq_obj1id, lips) and np.all(m.eq_type == mj.mjtEq.mjEQ_CONNECT)
    assert [m.equality('vacuum_'+k).id for k in names] == list(range(28))
    assert np.array_equal(a['qpos'][:, CJ], a['compression'])
    assert np.array_equal(a['qpos'][:, SJ], a['lateral'])
    assert 0 <= a['compression'].min() and a['compression'].max() <= STROKE
    # The two transverse coordinates share a circular end stop.
    radius = np.linalg.norm(a['lateral'], axis=-1)
    assert radius.max() <= LATERAL+1e-12 and radius[-1].max() < 1e-5
    assert a['compression'][-1].max() < 1e-5
    assert np.isclose(radius.max()*1000, cups['peak_shear_mm'])
    assert np.isclose(radius[a['sealed']].max()*1000, cups['sealed_shear_mm'])
    passive = radius[round(10/DT):].max(axis=(0, 2))
    assert np.allclose(passive*1000, cups['passive_shear_mm_LR']) and np.all(passive > 0)
    return skin


def check_release(a, stats):
    # Use the same absolute interval for the elastic and rigid comparisons.
    start, off, end, last = [round(t/DT) for t in (7.84, VALVE_OFF, VAC_STOP, 9.)]
    assert not a['valves'][:, 0].any()
    assert np.array_equal(np.flatnonzero(a['valves'][:, 1]), np.arange(round(VAC_START/DT), off))
    assert a['attached'][start:end].all() and not a['attached'][end:].any()
    assert np.isclose(stats['release_s'], a['time'][end])
    xyz = a['qpos'][start:last+1, -7:-4]
    excursion = np.ptp(xyz, axis=0)*1000
    drift = np.linalg.norm(xyz-xyz[0], axis=1).max()*1000
    assert drift < 1.0 and excursion[0] < 1.0, (drift, excursion)
    assert np.isclose(stats['cups']['release_forward_excursion_mm'], 1000*np.ptp(xyz[off-start:, 0]))
    if DEFORM:
        assert start == off and np.isclose(stats['cups']['vent_s'], VENT)
        # Pressure decays over the full vent interval on contacts still sealed.
        force = VAC_FORCE*smooth((VAC_STOP-a['time'][off:end])/VENT)
        assert np.allclose(a['vac_force'][off:end], force[:, None, None]*a['sealed'][off:end])
        assert a['sealed'][off, 1].all() and a['compression'][last].max() < .0001
        assert a['hit'][end,1] and a['compression'][end,1].max() > .0001
        assert not np.any(a['vac_force'][end:last])
    hits = np.flatnonzero(a['hit'][end:last,1])
    return dict(window_s=[7.84, 9.], valve_off_s=VALVE_OFF, detached_s=VAC_STOP,
                contacts_at_detach=int(a['hit'][end,1]),
                last_passive_contact_s=float(a['time'][end+hits[-1]]) if len(hits) else None,
                peak_at_detach_mm=float(1000*a['compression'][end,1].max()),
                excursion_xyz_mm=excursion.tolist(), net_xyz_mm=((xyz[-1]-xyz[0])*1000).tolist(),
                max_distance_from_start_mm=float(drift))


def check_support(m, d, a, ext):
    """Distinguish carton centre height from a tilted corner in soft contact."""
    q = a['qpos']
    centre = 1000*abs(q[:, -5]-Z)
    depth = 1000*(TABLE+ext[:, 2]-q[:, -5])
    peak = int(np.argmax(depth))
    d.qpos[:] = q[peak]
    mj.mj_forward(m, d)
    pair = {m.geom(name).id for name in ('table_surface', 'carton_collision')}
    measured = max(-1000*c.dist for c in d.contact if set(c.geom) == pair)
    assert np.isclose(measured, depth[peak], atol=1e-7)
    assert centre.max() < .5
    # Use the same regression limit for both contact models.
    historical = .5
    limit = historical
    count = int(np.count_nonzero(depth > historical))
    assert measured <= limit, (measured, a['time'][peak])
    return dict(max_abs_centre_height_error_mm=float(centre.max()),
                max_corner_penetration_mm=float(measured), peak_time_s=float(a['time'][peak]),
                historical_limit_mm=historical, historical_limit_passed=(count == 0),
                samples_above_historical_limit=count, local_regression_limit_mm=limit)


def check_viewer(m, a):
    """Compare the actual embedded Float32 samples with the matching NPZ."""
    html = (RESULTS/'index.html').read_bytes()

    def script(name):
        marker = b'id="'+name+b'">'
        start = html.index(marker)+len(marker)
        return memoryview(html)[start:html.index(b'</script>', start)]

    info = json.loads(bytes(script(b'info')))
    compressed = base64.b64decode(script(b'archive'), validate=True)
    del html
    cups = info['cups']
    assert info['count'] == len(a['qpos']) and np.isclose(info['dt'], DT)
    assert info['carton'] == m.body('carton').id
    assert np.isclose(info['clearance'][1]-info['clearance'][0], .6, atol=1e-6)
    assert bool(cups.get('rigid', False)) == (not DEFORM)
    fields = [(info['yaw'], a['yaw'], '<f4'), (info['attached'], a['attached'], 'u1'),
              (info['poses'][str(info['carton'])], a['qpos'][:, -7:], '<f4')]
    if DEFORM:
        assert np.allclose([cups['stroke'], cups['shear']], [STROKE, LATERAL])
        assert len(cups['shapes']) == 2 and all(len(s['dv']) == 3 for s in cups['shapes'])
        for key in ('compression', 'lateral', 'valves', 'sealed', 'force'):
            fields.append((cups[key], a['cup_force' if key == 'force' else key],
                           'u1' if key in ('valves', 'sealed') else '<f4'))
    # Seek in order so large textures and meshes only pass through gzip once.
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as data:
        for (offset, size), expected, dtype in sorted(fields, key=lambda f: f[0][0]):
            data.seek(offset)
            actual = np.frombuffer(data.read(size), dtype=dtype)
            assert np.array_equal(actual, expected.astype(dtype).ravel()), (offset, size)
        data.read()  # also verify the gzip checksum
    return info['count']


def check_videos():
    files = {}
    for name in ('head', 'top', 'front_fisheye', 'overview', 'K200', 'dual-camera', 'cups'):
        path = RESULTS/(name+'.mp4')
        meta = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames,avg_frame_rate,width,height,duration', '-of', 'json', path]))['streams'][0]
        assert int(meta['nb_frames']) == 600 and meta['avg_frame_rate'] == '25/1' and float(meta['duration']) == 24
        size = (1920, 1080) if name in ('dual-camera', 'K200', 'cups') else (640, 480)
        assert (meta['width'], meta['height']) == size
        files[name] = meta
    return files


def check(*, videos=True):
    m = mj.MjModel.from_xml_path(str(SCENE))
    with np.load(RESULTS/'motion.npz') as f:
        a = dict(f)
    stats = json.loads((RESULTS/'metrics.json').read_text())
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    assert m.ncam == 7 and m.neq == (28 if DEFORM else 2) and not d.eq_active.any()
    assert np.allclose(d.qpos[AJ], HOME, atol=1e-9)
    for s in 'LR':
        p = FIT['arm'][s]
        expected = np.array(p['pad_array_center_m'])+[0, 0, SHOULDER-1.324]
        assert np.max(abs(d.site('pad_'+s).xpos-expected)) < 1e-8
        assert np.max(abs(d.body('suction_'+s).xmat.reshape(3, 3)[:, 0]-p['normal'])) < 1e-8
    assert np.max(abs(plan(m)-a['ctrl'])) < 1e-9
    q = a['qpos']
    assert q.shape == (24001, m.nq) and m.nq == (105 if DEFORM else 21)
    assert a['qvel'].shape == (len(q), m.nv) and m.nv == m.nq-1
    assert np.allclose(a['time'], DT*np.arange(len(q))) and np.isfinite(q).all()
    skin = check_cups(m, d, a, stats)
    release = check_release(a, stats)
    samples = check_viewer(m, a)
    R = Rotation.from_quat(np.roll(q[:, -4:], -1, axis=1)).as_matrix()
    yaw = np.rad2deg(np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])))+90
    assert np.max(abs(yaw-a['yaw'])) < 1e-8
    assert abs(yaw[-1]-180) < .1 and np.max(abs(q[-1, AJ]-HOME)) < 1e-5
    assert np.isclose(yaw[-1], stats['rotation_deg']['24'])
    ext = abs(R)@m.geom('carton_collision').size
    support = check_support(m, d, a, ext)
    edge = np.stack([q[:, -7]-NEAR-ext[:, 0], NEAR+DEPTH-q[:, -7]-ext[:, 0],
                     q[:, -6]-SEAM+LINE_LENGTH-ext[:, 1], SEAM+DECK_LENGTH-q[:, -6]-ext[:, 1]])
    assert edge.min() > 0
    # Check distances between non-adjacent arm links every 10 ms.
    pairs = []
    for s in 'LR':
        for i in range(1, 5):
            for j in range(i+3, 8):
                pairs.append((m.geom(f'hull_Link{i}_{s}').id, m.geom(f'hull_Link{j}_{s}').id))
    nearest = (10.,)
    for n in range(0, len(q), 10):
        d.qpos[:] = q[n]
        mj.mj_forward(m, d)
        for g, h in pairs:
            nearest = min(nearest, (mj.mj_geomDistance(m, d, g, h, 2., None),
                                    m.geom(g).name, m.geom(h).name, n*DT))
    assert nearest[0] > 0, nearest
    checked = verify_assets()
    copied = [p for p in checked if p.startswith(('assets/carton/', 'assets/tables/'))]
    files = check_videos() if DEFORM and videos else {}
    products = [SCENE, RESULTS/'metrics.json', RESULTS/'motion.npz', RESULTS/'index.html',
                RESULTS/'cup-tests.json', RESULTS/'strokes.csv', RESULTS/'lateral.csv']
    if DEFORM:
        products.append(D/'measurement/evidence.jpg')
    products.extend(RESULTS/(name+'.mp4') for name in files)
    return dict(deformation_enabled=DEFORM, bellows=skin, cups_checked=28, viewer_samples=samples,
                individual_grips_checked=28 if DEFORM else 0, release=release, support=support,
                copied_files_verified=len(copied), assets_verified=len(checked),
                gap_to_rectangular_support_mm=(1000*edge.min(axis=1)).tolist(),
                link_hulls_sampled_minimum=nearest, video_streams=files,
                sha256={str(p.relative_to(D)): digest(p) for p in products})


if __name__ == '__main__':
    report = json.dumps(check(), indent=2)
    (RESULTS/'verification.json').write_text(report+'\n')
    print(report)
