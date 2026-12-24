"""Isolated K200 tests for contact, vacuum, transverse load and spring return."""
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import (CJ, D, DEFORM, DT, HOME, K_CUP, K_SIDE, LATERAL, RESULTS, SJ,
                   STROKE, scene)
from motion import VENT, smooth
from physics import Engine

OFF = (False, False)
HALF_FACE = .0205
LOAD_N = .29
OBSERVE_MS = (10, 50, 100, 250)


def fixture():
    # Original robot, same springs, contacts, collision masks and control gains.
    # The 41 mm test face is just large enough to seal a single lip.
    root = scene(False)
    root.find('option').set('gravity', '0 0 0')
    test = root.find(".//geom[@name='carton_collision']")
    test.set('size', ' '.join([str(HALF_FACE)]*3))
    test.set('mass', '.065')
    for mesh in root.findall('./asset/mesh[@file]'):
        mesh.set('file', str(D / mesh.get('file')))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return Engine(model, np.tile(HOME, (round((3+VENT)/DT), 1)),
                  half=model.geom('carton_collision').size)


def rebound(e, index, step):
    """Observe the signed in-plane return at the same times for every cup."""
    sj = SJ[divmod(index, 14)]
    samples = []
    for prev, ms in zip((0, *OBSERVE_MS), OBSERVE_MS):
        for _ in range(round((ms-prev)*.001/DT)):
            step()
        samples.append(e.d.qpos[sj])
    trace = np.array(samples)
    assert np.linalg.norm(trace[-1]) < .00005, (index, trace)
    assert not e.d.warning.number.any()
    return (trace*1000).tolist()


def radial_stop(e, index):
    # A diagonal load distinguishes a circular bound from per-axis clamps.
    e.reset()
    d = e.d
    ij = divmod(index, 14)
    sj = SJ[ij]
    unit = np.array([1-2*(index%2), 1-2*((index//2)%2)]) / np.sqrt(2.)
    d.qfrc_applied[sj] = 1.5*K_SIDE*LATERAL*unit
    for _ in range(round(.100/DT)):
        e.step(OFF)
        assert np.linalg.norm(d.qpos[sj]) <= LATERAL+1e-12
    radius = np.linalg.norm(d.qpos[sj])
    assert np.allclose(d.qpos[sj], LATERAL*unit, atol=1e-6), (index, d.qpos[sj])
    assert d.qvel[sj] @ unit < 1e-6
    d.qfrc_applied[sj] = 0
    trace = rebound(e, index, lambda: e.step(OFF))
    assert 0 < np.dot(trace[0], unit) < 1000*radius
    return dict(radius_mm=1000*radius, return_yz_mm=trace)


def single(e, index):
    e.reset()
    m, d = e.m, e.d
    ij = divmod(index, 14)
    cj, sj = CJ[ij], SJ[ij]
    lip = e.lips[index]
    at = d.xpos[lip].copy()
    R = d.xmat[lip].reshape(3, 3).copy()
    quat = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    on = (index < 14, index >= 14)
    geom = m.geom('cup_'+m.body(lip).name[4:]).id

    def place(depth, offset=(0., 0.), velocity=(0., 0.)):
        d.qpos[-7:-4] = at + R @ [HALF_FACE-depth, *offset]
        d.qpos[-4:] = quat
        d.qvel[-6:-3] = R @ [0., *velocity]
        d.qvel[-3:] = 0
        mj.mj_forward(m, d)

    def isolated():
        for g, h in d.contact.geom:
            if g == e.cart:
                g, h = h, g
            if h == e.cart:
                assert g == geom, (index, m.geom(g).name)

    def passive_step():
        e.step(OFF)
        isolated()
        assert not e.attached and not d.qfrc_applied.any()

    def grip_step():
        e.step(on)
        isolated()
        assert e.sealed.sum() == 1 and e.sealed[ij]
        assert not d.qfrc_applied[SJ].any()

    # Vacuum in air, axial passive press and withdrawal with valves shut.
    place(-.030)
    for _ in range(30):
        e.step(on)
        assert not e.attached and not d.qfrc_applied.any()
    assert abs(d.qpos[CJ]).max() < 1e-8 and abs(d.qpos[SJ]).max() < 1e-8
    stages = []
    for i in range(180):
        place(.008*smooth(i/100))
        passive_step()
        stages.append(d.qpos[CJ].ravel())
    passive = stages[-1][index]
    place(-.03)
    for _ in range(200):
        passive_step()
    relaxed = abs(d.qpos[CJ]).max()

    # Start a new test from just-touching. Leave the light block free to move.
    e.reset()
    d = e.d
    place(.00002)
    for _ in range(300):
        grip_step()
        assert not np.delete(d.qfrc_applied[CJ].ravel(), index).any()
        stages.append(d.qpos[CJ].ravel())
    active = stages[-1][index]
    other = np.delete(stages, index, axis=1).max()
    # The vent starts at full pressure and can release early near free length.
    pressure = d.qfrc_applied[cj]
    detached = None
    nvent = round(VENT/DT)
    for i in range(nvent+250):
        e.step(OFF)
        if i == nvent//2:
            assert e.attached and np.isclose(d.qfrc_applied[cj], pressure/2, atol=.02)
        if not e.attached and detached is None:
            detached = i*DT
    assert detached is not None and VENT/2 < detached <= VENT+DT
    assert not e.attached and not d.qfrc_applied.any()
    released = abs(d.qpos[CJ]).max()
    assert .006 < passive < .0081 and .014 < active <= STROKE, (index, passive, active)
    assert other < .00025 and max(relaxed, released) < .0001, (index, other, relaxed, released)
    assert not d.warning.number.any()

    # Slide the test face at a known tangential velocity under axial preload.
    # The lip receives only contact forces. Withdraw the face for the return.
    tangential = {}
    for axis, label in enumerate('YZ'):
        e.reset()
        d = e.d
        for i in range(120):
            place(.008*smooth(i/100))
            passive_step()
        step = .0035/80*np.eye(2)[axis]
        for i in range(80):
            place(.008, step*i, step/DT)
            passive_step()
        bend = d.qpos[sj]
        assert .001 < bend[axis] < .0035 and abs(bend[1-axis]) < .0001, (index, bend)
        assert .006 < d.qpos[cj] < .0081
        place(-.03)
        trace = rebound(e, index, passive_step)
        assert 0 < trace[0][axis] < bend[axis]*1000
        tangential[label] = dict(push_yz_mm=(bend*1000).tolist(), return_yz_mm=trace)

    # Load the free block, never a slide. A virtual angular guide keeps the
    # test face parallel during these trials only. All translations stay free.
    e.reset()
    d = e.d
    place(.00002)
    for _ in range(300):
        grip_step()

    def guided_step():
        d.qpos[-4:] = quat
        d.qvel[-3:] = 0
        grip_step()

    loaded = {}
    for axis, label in enumerate('YZ'):
        for sign in (1, -1):
            # Ramp the load so the block cannot strike a neighbouring cup
            # during the initial transient. Remove it abruptly to see return.
            direction = sign*LOAD_N*R[:, axis+1]
            for i in range(round(.240/DT)):
                d.xfrc_applied[e.box, :3] = direction*smooth(i*DT/.080)
                guided_step()
            bend = d.qpos[sj]
            assert abs(bend[axis]-sign*LOAD_N/K_SIDE) < .0001, (index, label, bend)
            assert abs(bend[1-axis]) < .0001 and d.qpos[cj] > .014
            d.xfrc_applied[e.box] = 0
            trace = rebound(e, index, guided_step)
            assert 0 < sign*trace[0][axis] < abs(bend[axis])*1000
            loaded[('+' if sign > 0 else '-')+label] = dict(
                loaded_yz_mm=(bend*1000).tolist(), return_yz_mm=trace)
    return dict(cup=m.body(lip).name[4:], passive_mm=passive*1000, vacuum_mm=active*1000,
                neighbours_max_mm=other*1000, after_withdraw_mm=relaxed*1000,
                after_vent_mm=released*1000, detached_after_s=detached,
                passive_lateral=tangential, sealed_lateral=loaded,
                radial_stop=radial_stop(e, index))


def rigid_check(e):
    m, d = e.m, e.d
    assert m.nq == 21 and m.nv == 20 and m.neq == 2 and m.nskin == 0
    assert not np.any(m.jnt_type == mj.mjtJoint.mjJNT_SLIDE)
    assert not any(m.body(i).name.startswith(('lip_', 'stem_')) for i in range(m.nbody))
    cups = sorted(e.cups, key=e.cups.get)
    assert len(cups) == 28
    plates = np.repeat([m.body('suction_'+s).id for s in 'LR'], 14)
    assert np.array_equal(m.geom_bodyid[cups], plates)

    def local():
        delta = d.geom_xpos[cups] - d.xpos[plates]
        return np.einsum('nij,ni->nj', d.xmat[plates].reshape(-1, 3, 3), delta)

    rest = local()
    d.xfrc_applied[plates[[0, -1]], :3] = [2., 1., -1.]
    for _ in range(100):
        e.step(OFF)
    err = np.linalg.norm(local()-rest, axis=1)
    assert err.max() < 1e-12 and not d.warning.number.any()
    return dict(mode='rigid', passed=len(cups), slides=0, stop_mm=0, lateral_stop_mm=0,
                max_relative_motion_mm=err.max()*1000)


def check():
    e = fixture()
    if DEFORM:
        tests = [single(e, j) for j in range(28)]
        # Saturate every axial spring without contact constraints, then unload.
        e.reset()
        e.d.qfrc_applied[CJ] = 1.5*K_CUP*STROKE
        e.advance(100)
        stop = e.d.qpos[CJ]
        assert np.allclose(stop, STROKE, atol=1e-6)
        e.d.qfrc_applied[CJ] = 0
        e.advance(300)
        assert abs(e.d.qpos[CJ]).max() < 1e-7
        report = dict(mode='elastic', passed=len(tests), slides=84, stop_mm=1000*stop.min(),
                      lateral_stop_mm=min(t['radial_stop']['radius_mm'] for t in tests),
                      vent_s=VENT, load_N=LOAD_N, load_angular_guide=True,
                      return_times_ms=OBSERVE_MS, tests=tests)
    else:
        report = rigid_check(e)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/'cup-tests.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report['mode'], 'passed', report['passed'], 'individual cups')


if __name__ == '__main__':
    check()
