"""K200 vacuum bellows with axial compression and two transverse slides."""
from functools import lru_cache
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np


ASSETS = Path(__file__).resolve().parent / 'assets'
# The insert is rigid. Compress the three folds between the end of the neck
# and the start of the flared lip. The lip translates without changing shape.
NECK, FLARE = -.036, -.005


@lru_cache(maxsize=2)
def template(side='L'):
    """Return (positions, normals, faces, lip weights) at zero travel.

    Origin is the uncompressed lip centre. For travel (x, y, z) in metres,
    apply -x*w along X and (y,z)*lateral_weights(w) along Y and Z.
    All 14 copies on a plate have the same profile and
    winding. Keep the original sharp-edge splits and each side's ring phase.
    """
    if side not in ('L', 'R'):
        raise ValueError(side)
    obj = ASSETS / 'k200' / f'k200_TCP_Link_{side}_green.obj'
    lines = obj.read_text().splitlines()

    def first_ring_set(prefix):
        records = [line[len(prefix):] for line in lines if line.startswith(prefix)]
        if len(records) % 14:
            raise ValueError(f'Expected 14 identical bellows in {obj}')
        return records[:len(records)//14]

    v = np.loadtxt(first_ring_set('v '))
    n = np.loadtxt(first_ring_set('vn '), dtype=np.float32)
    pairs = np.loadtxt([r.replace('//', ' ') for r in first_ring_set('f ')], dtype=np.int32)
    f = pairs[:, ::2] - 1
    if (not np.array_equal(pairs[:, ::2], pairs[:, 1::2]) or
            v.shape != n.shape or f.min() != 0 or f.max() != len(v)-1):
        raise ValueError(f'Unexpected bellows topology in {obj}')
    v[:, 1:] -= v[:, 1:].mean(axis=0)
    # Remove sub-micron numerical noise from the GLB -> TCP transform.
    v[:, 0] = np.round(v[:, 0] - v[:, 0].max(), 6)
    if v[:, 0].min() != -.043:
        raise ValueError(f'Unexpected free height in {obj}')
    w = np.clip((v[:, 0] - NECK) / (FLARE - NECK), 0., 1.)
    return v.astype(np.float32), n, f, w.astype(np.float32)


def lateral_weights(w):
    """Cubic deflection, with zero slope at both ends of the flexible wall."""
    return w*w*(3-2*w)


def _skin(side, name, center):
    """MuJoCo .skn binary in the uncompressed lip frame."""
    v, _, faces, weight = template(side)
    lateral = lateral_weights(weight)
    # stem only moves axially, lip inherits that motion and slides transversely.
    # The signed correction (weight-lateral) gives an exactly linear axial
    # profile while the transverse profile bends smoothly. The three weights
    # sum to one at every vertex. These bones translate without any rotation.
    bones = [('suction_'+side, -center, 1-weight),
             ('stem_'+name, (0, 0, 0), weight-lateral),
             ('lip_'+name, (0, 0, 0), lateral)]
    data = bytearray(struct.pack('<4i', len(v), 0, len(faces), len(bones)))
    data.extend(v.astype('<f4', copy=False).tobytes())
    data.extend(faces.astype('<i4', copy=False).tobytes())
    for body, offset, w in bones:
        ids = np.flatnonzero(w)
        data.extend(struct.pack('<40s7fi', body.encode(), *offset, 1., 0., 0., 0., len(ids)))
        data.extend(ids.astype('<i4').tobytes())
        data.extend(w[ids].astype('<f4', copy=False).tobytes())
    return data


def add_bellows(asset, bodies):
    """Replace the two rigid CAD cup arrays after mechanical.add_visuals."""
    if 'lip_L_00' not in bodies:
        return  # In rigid mode the original CAD arrays are the visual meshes.
    folder = ASSETS / 'bellows'
    folder.mkdir(exist_ok=True)
    for side in 'LR':
        tcp = bodies['TCP_Link_'+side]
        rigid = f'k200_TCP_Link_{side}_green'
        tcp.remove(tcp.find(f"geom[@mesh='{rigid}']"))
        asset.remove(asset.find(f"mesh[@name='{rigid}']"))
        for i in range(14):
            name = f'{side}_{i:02d}'
            center = np.fromstring(bodies['stem_'+name].get('pos'), sep=' ')
            path = folder / f'bellow_{name}.skn'
            data = _skin(side, name, center)
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
            ET.SubElement(asset, 'skin', name=path.stem, file=f'assets/bellows/{path.name}',
                          material='k200_green', group='1')


def check_bellows(m):
    """Check native vertices against the three slide coordinates in fresh data."""
    import mujoco as mj
    if m.nskin == 0:
        for s in 'LR':
            assert m.geom(f'k200_TCP_Link_{s}_green').id >= 0
            assert mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f'lip_{s}_00') == -1
        return dict(cups=28, mode='rigid', slides=0)
    d = mj.MjData(m)
    if m.nkey:
        mj.mj_resetDataKeyframe(m, d, 0)
    sc = mj.MjvScene(m, maxgeom=m.ngeom+m.nskin+m.nsite+100)
    names = [f'{s}_{i:02d}' for s in 'LR' for i in range(14)]
    joints = np.array([[m.joint(j+name).id for j in ('spring_', 'shearY_', 'shearZ_')]
                       for name in names])
    stroke, sy, sz = m.jnt_range[joints[0], 1]
    assert m.nskin == len(names) and 0 < stroke < FLARE-NECK and sy > 0 and sz > 0
    assert np.allclose(m.jnt_range[joints], [[0, stroke], [-sy, sy], [-sz, sz]])
    addresses = m.jnt_qposadr[joints]
    ramp = np.linspace(0., 1., len(names))
    phase = 2*np.pi*np.arange(len(names))/len(names)
    lateral = np.column_stack((sy*np.cos(phase), sz*np.sin(phase)))
    error = 0.
    for q in (np.zeros_like(joints, dtype=float), np.column_stack((stroke*ramp, lateral)),
              np.column_stack((stroke*ramp[::-1], -lateral))):
        d.qpos[addresses] = q
        mj.mj_forward(m, d)
        mj.mjv_updateScene(m, d, mj.MjvOption(), None, mj.MjvCamera(), mj.mjtCatBit.mjCAT_ALL, sc)
        for name, (x, y, z) in zip(names, q):
            hand = d.body('suction_'+name[0])
            v, _, _, w = template(name[0])
            ref = v + m.body('stem_'+name).pos
            ref[:, 0] -= x*w
            ref[:, 1:] += lateral_weights(w)[:, None]*[y, z]
            k = m.skin('bellow_'+name).id
            start = m.skin_vertadr[k]
            p = sc.skinvert.reshape(-1, 3)[start:start+m.skin_vertnum[k]]
            actual = (p-hand.xpos) @ hand.xmat.reshape(3, 3)
            err = float(np.max(np.abs(actual-ref)))
            assert err < 1.e-6, (name, x, err)
            error = max(error, err)
    return dict(cups=int(m.nskin), vertices=int(m.nskinvert), slides=int(joints.size),
                stroke_mm=float(1000*stroke), shear_yz_mm=[float(1000*sy), float(1000*sz)],
                max_vertex_error_mm=1000*error)
